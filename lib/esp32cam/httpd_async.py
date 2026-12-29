"""
Async HTTP server for ESP32-CAM using uasyncio.

Provides non-blocking HTTP handling with concurrent MJPEG streaming.
Includes the FULL Control Panel UI PLUS simplified Video Recording on the stream page.

Fixes over the previous version:
- Content-Length now counts UTF-8 BYTES (emoji in the pages used to cut
  off the tail of every response),
- POST bodies are decoded once for the JSON endpoints, while /api/upload
  keeps the raw bytes (binary-safe multipart parsing, filename
  sanitization, 64 KB size limit; the old parser corrupted binary uploads
  and crashed with UnboundLocalError when the filename was missing),
- GET /api/config strips passwords unless httpd.expose_secrets is true,
- /api/settings deep-merges over the stored config instead of replacing
  it (it used to force-enable webhook/MQTT and randomize the client id),
- deleting files is POST-only,
- `import asyncio` with a uasyncio fallback for newer MicroPython.

Copyright (C) 2026 ESP32-CAM Suite Contributors
License: GPL-3.0-or-later
"""

try:
    import asyncio
except ImportError:
    import uasyncio as asyncio
import os
import gc
import json
import time
from .log import get_logger
from .framehub import FrameHub
from .version import VERSION, BUILD_DATE

log = get_logger("httpd_async")

# Subtle version footer shared by every page (see _with_footer).
_FOOTER_HTML = ('<p style="text-align:center;color:#888;font-size:12px;margin:20px 0;">'
                'ESP32-CAM Suite v%s</p>' % VERSION)
_GALLERY_EXTS = (".jpg", ".jpeg", ".mjpeg", ".avi")

# MicroPython's wait_for raises the built-in TimeoutError; CPython may raise
# asyncio.TimeoutError. Catch whichever exists.
_TIMEOUT_ERRORS = (TimeoutError,)
if getattr(asyncio, "TimeoutError", None) is not None \
        and asyncio.TimeoutError not in _TIMEOUT_ERRORS:
    _TIMEOUT_ERRORS += (asyncio.TimeoutError,)

# os.ilistdir (MicroPython) yields tuples; CPython only has os.scandir whose
# entries carry .name. The gallery listing works with either.
_ilistdir = getattr(os, "ilistdir", None) or os.scandir


class AsyncHTTPServer:
    """Async HTTP server using uasyncio."""

    def __init__(self, camera=None, led=None, config=None, battery=None,
                 diagnostics=None, video_recorder=None, frame_hub=None):
        self.camera = camera
        self.led = led
        self.config = config
        self.battery = battery
        self.diagnostics = diagnostics
        self.video_recorder = video_recorder
        # One shared capture loop for the stream and the recorder. Callers
        # that pre-date the hub keep working: one is built from the camera.
        if frame_hub is None and camera is not None:
            frame_hub = FrameHub(camera)
        self.frame_hub = frame_hub
        self._server = None
        self._running = False
        self._port = 80

    async def start(self, port=80):
        if self._running:
            log.warning("Server already running")
            return
        self._port = port
        self._server = await asyncio.start_server(self._handle_client, '0.0.0.0', port)
        self._running = True
        log.info("Async HTTP server started on port %d", port)

    async def serve_forever(self):
        log.info("Serving requests asynchronously...")
        while self._running:
            await asyncio.sleep(1)

    def stop(self):
        self._running = False
        if self._server:
            try:
                self._server.close()
            except Exception as e:
                log.error("Failed to close server: %s", e)
            self._server = None
        log.info("Async HTTP server stopped")

    async def _handle_client(self, reader, writer):
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            try:
                request_str = request_line.decode('utf-8').strip()
            except:
                request_str = request_line.decode('latin-1').strip()
            parts = request_str.split(' ')
            if len(parts) < 2:
                return
            method = parts[0]
            path = parts[1]
            log.debug("%s %s", method, path)

            headers = {}
            content_length = 0
            while True:
                line = await reader.readline()
                if not line or line == b'\r\n' or line == b'\n':
                    break
                try:
                    line_str = line.decode('utf-8').strip()
                except:
                    line_str = line.decode('latin-1').strip()
                if ':' in line_str:
                    key, value = line_str.split(':', 1)
                    headers[key.strip().lower()] = value.strip()
                    if key.strip().lower() == 'content-length':
                        content_length = int(value.strip())

            body = b''
            if content_length > 0:
                try:
                    body = await reader.readexactly(content_length)
                except:
                    body = await reader.read(content_length)

            if method == 'GET':
                await self._handle_get(writer, path)
            elif method == 'POST':
                await self._handle_post(writer, path, headers, body)
            else:
                await self._send_response(writer, 405, "Method Not Allowed")
        except Exception as e:
            log.debug("Client handler error: %s", e)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except:
                pass

    async def _handle_get(self, writer, path):
        if path == '/':
            await self._serve_status_page(writer)
        elif path == '/settings':
            await self._serve_settings_page(writer)
        elif path == '/stream':
            await self._serve_stream_page(writer)
        elif path == '/mjpeg':
            await self._serve_mjpeg_stream(writer)
        elif path == '/capture':
            await self._serve_snapshot(writer)
        elif path == '/api/snap':
            await self._handle_api_snap(writer)
        elif path == '/api/status':
            await self._serve_api_status(writer)
        elif path == '/api/config':
            await self._serve_api_config(writer)
        elif path == '/api/battery':
            await self._serve_api_battery(writer)
        elif path == '/api/diagnostics':
            await self._serve_api_diagnostics(writer)
        elif path == '/api/video/status':
            await self._serve_api_video_status(writer)
        elif path.startswith('/api/gallery'):
            await self._serve_api_gallery(writer)
        elif path == '/gallery':
            await self._serve_gallery_index(writer)
        elif path.startswith('/gallery/download'):
            query = self._query(path)
            await self._serve_gallery_file(writer, query.get('name', ''),
                                         download=True)
        elif path.startswith('/gallery/'):
            filename = path.split('/gallery/', 1)[1]
            await self._serve_gallery_file(writer, filename, download=False)
        elif path.startswith('/api/delete'):
            # Deleting is POST-only (the gallery buttons use fetch POST);
            # a GET link that destroys files was an accident waiting to
            # happen (web crawler / prefetch).
            await self._send_response(writer, 405, "Use POST (gallery buttons)")
        else:
            await self._send_response(writer, 404, "Not Found")

    async def _handle_post(self, writer, path, headers, body):
        # JSON endpoints get a decoded string; /api/upload keeps the raw
        # bytes (binary-safe).
        if isinstance(body, (bytes, memoryview)):
            body_str = bytes(body).decode('utf-8', 'replace')
        else:
            body_str = body
        if path == '/api/led':
            await self._handle_api_led(writer, body_str)
        elif path == '/api/config':
            await self._handle_api_config_update(writer, body_str)
        elif path == '/api/settings':
            await self._handle_api_settings_save(writer, body_str)
        elif path == '/api/reboot':
            await self._handle_api_reboot(writer)
        elif path == '/api/upload':
            await self._handle_api_upload(writer, headers, body)
        elif path == '/api/video/start':
            await self._handle_api_video_start(writer, body_str)
        elif path == '/api/video/stop':
            await self._handle_api_video_stop(writer)
        elif path.startswith('/api/gallery/delete'):
            await self._handle_api_gallery_delete(writer, body_str)
        elif path.startswith('/api/delete'):
            await self._handle_api_delete(writer, path)
        else:
            await self._send_response(writer, 404, "Not Found")

    async def _serve_status_page(self, writer):
        html = """<!DOCTYPE html>
<html>
<head>
    <title>ESP32-CAM Control Panel (Async)</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f4f4f9; }
        h1, h2 { color: #333; }
        .card { background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }
        button { padding: 10px 20px; margin: 5px; cursor: pointer; background: #007bff; color: white; border: none; border-radius: 4px; font-size: 14px; }
        button:hover { background: #0056b3; }
        button.danger { background: #dc3545; }
        button.danger:hover { background: #c82333; }
        input[type="file"] { margin: 10px 0; }
        #upload-status { margin-top: 10px; font-weight: bold; }
        .top-indicators { position: fixed; top: 10px; right: 10px; display: flex; flex-direction: column; gap: 8px; z-index: 1000; }
        .indicator { background: white; padding: 8px 15px; border-radius: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); font-size: 14px; font-weight: bold; }
        .battery-status.low { color: #dc3545; } .battery-status.ok { color: #28a745; } .battery-status.na { color: #6c757d; }
        .diag-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 15px; }
        .diag-item { background: #f8f9fa; padding: 15px; border-radius: 6px; border-left: 4px solid #007bff; }
        .diag-item.warning { border-left-color: #ffc107; } .diag-item.danger { border-left-color: #dc3545; }
        .diag-label { font-size: 12px; color: #666; text-transform: uppercase; margin-bottom: 5px; }
        .diag-value { font-size: 18px; font-weight: bold; color: #333; }
        .diag-sub { font-size: 11px; color: #888; margin-top: 3px; }
        .async-badge { background: #28a745; color: white; padding: 4px 8px; border-radius: 4px; font-size: 12px; margin-left: 10px; vertical-align: middle; }
    </style>
</head>
<body>
    <div class="top-indicators"><div id="battery-indicator" class="indicator battery-status na">Battery: N/A</div></div>
    <h1>ESP32-CAM Control Panel <span class="async-badge">ASYNC</span></h1>
    
    <div class="card">
        <h2>System Status</h2>
        <div class="diag-grid">
            <div class="diag-item" id="diag-wifi"><div class="diag-label">WiFi</div><div class="diag-value">Loading...</div><div class="diag-sub">Signal: N/A</div></div>
            <div class="diag-item" id="diag-ram"><div class="diag-label">Free RAM</div><div class="diag-value">Loading...</div><div class="diag-sub">Usage: N/A</div></div>
            <div class="diag-item" id="diag-sd"><div class="diag-label">SD Card</div><div class="diag-value">Loading...</div><div class="diag-sub">Used: N/A</div></div>
            <div class="diag-item" id="diag-uptime"><div class="diag-label">Uptime</div><div class="diag-value">Loading...</div><div class="diag-sub">IP: N/A</div></div>
        </div>
    </div>

    <div class="card">
        <h2>Actions</h2>
        <p><a href="/stream" target="_blank"><button>🎥 Live Stream & Video</button></a>
        <a href="/capture" target="_blank"><button>Take Snapshot</button></a>
        <a href="/gallery"><button>Photo/Video Gallery</button></a>
        <a href="/settings"><button>⚙️ Settings</button></a></p>
    </div>

    <div class="card">
        <h2>Controls</h2>
        <p>
            <button onclick="controlLED('on')">LED On</button>
            <button onclick="controlLED('off')">LED Off</button>
            <button onclick="controlLED('flash')">Flash</button>
        </p>
    </div>

    <div class="card">
        <h2>OTA Update & Management</h2>
        <p><em>Upload small files (e.g., config.json). Files save to root (/).</em></p>
        <form id="upload-form">
            <input type="file" id="file-input" required>
            <button type="submit">Upload File</button>
        </form>
        <div id="upload-status"></div>
        <hr>
        <p><button class="danger" onclick="rebootDevice()">Reboot Device</button></p>
    </div>

    <script>
        function updateDiagnostics() {
            fetch('/api/diagnostics').then(r => r.json()).then(d => {
                var wifiEl = document.getElementById('diag-wifi');
                if (d.wifi.connected) {
                    wifiEl.querySelector('.diag-value').innerText = 'Connected (' + d.wifi.mode + ')';
                    wifiEl.querySelector('.diag-sub').innerText = 'Signal: ' + d.wifi.rssi_str + ' | IP: ' + d.wifi.ip;
                    wifiEl.className = 'diag-item';
                } else {
                    wifiEl.querySelector('.diag-value').innerText = 'Disconnected';
                    wifiEl.querySelector('.diag-sub').innerText = 'Mode: ' + d.wifi.mode;
                    wifiEl.className = 'diag-item danger';
                }
                var ramEl = document.getElementById('diag-ram');
                ramEl.querySelector('.diag-value').innerText = d.ram.free_kb + ' KB';
                ramEl.querySelector('.diag-sub').innerText = 'Usage: ' + d.ram.percent_used + '%';
                ramEl.className = 'diag-item ' + (d.ram.percent_used > 90 ? 'danger' : (d.ram.percent_used > 75 ? 'warning' : ''));
                
                var sdEl = document.getElementById('diag-sd');
                if (d.sd.mounted) {
                    sdEl.querySelector('.diag-value').innerText = d.sd.free_str + ' free';
                    sdEl.querySelector('.diag-sub').innerText = 'Used: ' + d.sd.percent_used + '% of ' + d.sd.total_str;
                    sdEl.className = 'diag-item ' + (d.sd.percent_used > 90 ? 'danger' : (d.sd.percent_used > 75 ? 'warning' : ''));
                } else {
                    sdEl.querySelector('.diag-value').innerText = 'Not mounted';
                    sdEl.querySelector('.diag-sub').innerText = 'Insert SD card';
                    sdEl.className = 'diag-item danger';
                }
                var uptimeEl = document.getElementById('diag-uptime');
                uptimeEl.querySelector('.diag-value').innerText = d.uptime_str;
                uptimeEl.querySelector('.diag-sub').innerText = 'IP: ' + d.wifi.ip;
            }).catch(e => console.log('Diagnostics update failed:', e));
        }
        function updateBattery() {
            fetch('/api/battery').then(r => r.json()).then(d => {
                var indicator = document.getElementById('battery-indicator');
                if (d.enabled && d.voltage !== null) {
                    indicator.innerText = '🔋 ' + d.voltage + 'V (' + d.percentage + '%)';
                    indicator.className = 'indicator battery-status ' + (d.low ? 'low' : 'ok');
                } else {
                    indicator.innerText = 'Battery: N/A';
                    indicator.className = 'indicator battery-status na';
                }
            }).catch(e => console.log('Battery update failed:', e));
        }
        updateDiagnostics(); updateBattery();
        setInterval(updateDiagnostics, 5000); setInterval(updateBattery, 10000);

        function controlLED(action) {
            fetch('/api/led', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: action}) })
            .then(r => r.json()).then(d => console.log(d));
        }
        document.getElementById('upload-form').addEventListener('submit', function(e) {
            e.preventDefault();
            var fileInput = document.getElementById('file-input');
            var statusDiv = document.getElementById('upload-status');
            var file = fileInput.files[0];
            if (!file) return;
            statusDiv.innerText = 'Uploading ' + file.name + '...'; statusDiv.style.color = 'blue';
            var formData = new FormData(); formData.append('file', file);
            fetch('/api/upload', { method: 'POST', body: formData })
            .then(r => r.json()).then(d => {
                if (d.status === 'ok') { statusDiv.innerText = 'Success! Saved ' + d.filename + '. Reboot to apply.'; statusDiv.style.color = 'green'; }
                else { statusDiv.innerText = 'Error: ' + d.message; statusDiv.style.color = 'red'; }
            }).catch(err => { statusDiv.innerText = 'Upload failed: ' + err; statusDiv.style.color = 'red'; });
        });
        function rebootDevice() {
            if (confirm('Are you sure you want to reboot the device?')) {
                fetch('/api/reboot', { method: 'POST' }).then(function() { alert('Rebooting...'); }).catch(function(err) { alert('Reboot command sent.'); });
            }
        }
    </script>
</body>
</html>"""
        await self._send_html(writer, self._with_footer(html))

    async def _serve_settings_page(self, writer):
        html = """<!DOCTYPE html>
<html>
<head>
    <title>ESP32-CAM Settings (Async)</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f4f4f9; }
        h1 { color: #333; }
        .card { background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }
        h2 { color: #555; border-bottom: 2px solid #eee; padding-bottom: 10px; margin-top: 0; }
        label { display: block; margin-top: 15px; font-weight: bold; color: #333; }
        input, select { width: 100%; padding: 10px; margin-top: 5px; box-sizing: border-box; border: 1px solid #ccc; border-radius: 4px; font-size: 14px; }
        .row { display: flex; gap: 10px; } .col { flex: 1; }
        button { padding: 12px 20px; margin-top: 20px; cursor: pointer; border: none; border-radius: 4px; font-size: 16px; font-weight: bold; }
        .btn-save { background: #28a745; color: white; width: 100%; } .btn-save:hover { background: #218838; }
        .btn-cancel { background: #6c757d; color: white; } #status { margin-top: 15px; font-weight: bold; text-align: center; }
    </style>
</head>
<body>
    <h1>⚙️ Device Settings</h1>
    <div class="card"><h2>System & App Mode</h2>
        <label>Application Mode:</label>
        <select id="app_mode">
            <option value="streamer">Live Streamer (Sync)</option>
            <option value="streamer_async">Live Streamer (Async)</option>
            <option value="video">Video Recorder</option>
            <option value="doorbell">Smart Doorbell</option>
            <option value="motion">Motion Detection</option>
            <option value="tank_monitor">Tank Monitor</option>
            <option value="timelapse">Timelapse</option>
        </select>
    </div>
    <div class="card"><h2>WiFi Network</h2>
        <label>SSID:</label><input type="text" id="wifi_ssid">
        <label>Password:</label><input type="password" id="wifi_password">
    </div>
    <div class="card"><h2>Camera</h2>
        <div class="row"><div class="col"><label>Resolution:</label>
            <select id="cam_size"><option value="QQVGA">QQVGA</option><option value="QVGA">QVGA</option><option value="VGA">VGA</option><option value="SVGA">SVGA</option><option value="XGA">XGA</option><option value="HD">HD</option></select>
        </div><div class="col"><label>Quality (0-100):</label><input type="number" id="cam_quality" min="0" max="100"></div></div>
    </div>
    <div class="card"><h2>Notifications</h2>
        <label>Webhook URL:</label><input type="text" id="wh_url">
        <label>MQTT Broker:</label><input type="text" id="mqtt_broker">
        <div class="row"><div class="col"><label>MQTT Port:</label><input type="number" id="mqtt_port"></div>
        <div class="col"><label>MQTT Prefix:</label><input type="text" id="mqtt_prefix"></div></div>
    </div>
    <button class="btn-save" onclick="saveSettings()">💾 Save & Reboot</button>
    <button class="btn-cancel" onclick="location.href='/'">Cancel</button>
    <div id="status"></div>
    <script>
        fetch('/api/config').then(r => r.json()).then(d => {
            document.getElementById('app_mode').value = d.app ? d.app.mode : 'streamer';
            document.getElementById('wifi_ssid').value = (d.wifi && d.wifi.sta) ? d.wifi.sta.ssid : '';
            document.getElementById('wifi_password').value = (d.wifi && d.wifi.sta) ? d.wifi.sta.password : '';
            document.getElementById('cam_size').value = d.camera ? d.camera.frame_size : 'QVGA';
            document.getElementById('cam_quality').value = d.camera ? d.camera.quality : 50;
            document.getElementById('wh_url').value = d.webhook ? d.webhook.url : '';
            document.getElementById('mqtt_broker').value = d.mqtt ? d.mqtt.broker : '';
            document.getElementById('mqtt_port').value = d.mqtt ? d.mqtt.port : 1883;
            document.getElementById('mqtt_prefix').value = d.mqtt ? d.mqtt.topic_prefix : 'home/esp32cam';
        });
        function saveSettings() {
            var status = document.getElementById('status'); status.innerText = 'Saving...'; status.style.color = 'blue';
            // Send only the fields this form edits. The server deep-merges
            // them over the stored config, so enabled/disabled flags and
            // every other setting are preserved instead of being force-reset
            // (the old payload silently enabled webhook + MQTT and
            // randomized the MQTT client id on every save). An empty
            // password field keeps the stored password (handled server-side).
            var payload = {
                app: { mode: document.getElementById('app_mode').value },
                wifi: { mode: 'sta', sta: { ssid: document.getElementById('wifi_ssid').value, password: document.getElementById('wifi_password').value, hostname: 'esp32cam' } },
                camera: { frame_size: document.getElementById('cam_size').value, quality: parseInt(document.getElementById('cam_quality').value) },
                webhook: { url: document.getElementById('wh_url').value },
                mqtt: { broker: document.getElementById('mqtt_broker').value, port: parseInt(document.getElementById('mqtt_port').value), topic_prefix: document.getElementById('mqtt_prefix').value }
            };
            fetch('/api/settings', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) })
            .then(r => r.json()).then(d => {
                if (d.status === 'ok') { status.innerText = 'Saved! Rebooting device...'; status.style.color = 'green'; setTimeout(() => location.href='/', 3000); }
                else { status.innerText = 'Error: ' + d.message; status.style.color = 'red'; }
            }).catch(e => { status.innerText = 'Error saving: ' + e; status.style.color = 'red'; });
        }
    </script>
</body>
</html>"""
        await self._send_html(writer, self._with_footer(html))

    async def _serve_stream_page(self, writer):
        html = """<!DOCTYPE html>
<html>
<head>
    <title>ESP32-CAM Live Stream (Async)</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: sans-serif; background: #222; color: #fff; text-align: center; margin: 0; padding: 10px; }
        img { max-width: 100%; border: 2px solid #555; border-radius: 4px; }
        button { padding: 12px 24px; font-size: 16px; margin: 15px 5px; cursor: pointer; background: #007bff; color: white; border: none; border-radius: 4px; }
        button:hover { background: #0056b3; }
        button:disabled { background: #555; cursor: not-allowed; }
        #snap-status { min-height: 24px; font-size: 14px; color: #28a745; }
        #vid-status { min-height: 24px; font-size: 14px; color: #dc3545; font-weight: bold; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>Live Stream</h1>
    <img src="/mjpeg" id="stream">
    <br>
    <button onclick="takeSnapshot()" id="snap-btn">Take Snapshot</button>
    <button onclick="toggleVideo()" id="vid-btn" style="background: #dc3545;">Start Video</button>
    <button onclick="location.href='/gallery'">Gallery</button>
    <button onclick="location.href='/'">Back to Control Panel</button>
    <div id="snap-status"></div>
    <div id="vid-status"></div>

    <script>
        function takeSnapshot() {
            var btn = document.getElementById('snap-btn');
            var stream = document.getElementById('stream');
            var status = document.getElementById('snap-status');
            btn.disabled = true; status.innerText = 'Saving...';
            var savedSrc = stream.src; stream.src = '';
            fetch('/api/snap').then(r => r.json()).then(d => {
                if (d.status === 'saved') { status.innerText = 'Saved to gallery'; }
                else { status.innerText = 'Failed: ' + (d.message || 'error'); status.style.color = '#dc3545'; }
            }).catch(e => { status.innerText = 'Error: ' + e; status.style.color = '#dc3545'; })
            .then(() => { stream.src = savedSrc; setTimeout(() => { status.innerText = ''; btn.disabled = false; }, 1500); });
        }

        let isRecording = false;
        function checkVideoStatus() {
            fetch('/api/video/status').then(r => r.json()).then(d => {
                const vidBtn = document.getElementById('vid-btn');
                const vidStatus = document.getElementById('vid-status');
                if (d.is_recording) {
                    isRecording = true;
                    vidBtn.innerText = 'Stop Video';
                    vidBtn.style.background = '#28a745';
                    vidStatus.innerText = '🔴 Recording: ' + d.filename;
                } else {
                    isRecording = false;
                    vidBtn.innerText = 'Start Video';
                    vidBtn.style.background = '#dc3545';
                }
            }).catch(e => console.log('Video status check failed:', e));
        }

        function toggleVideo() {
            const vidBtn = document.getElementById('vid-btn');
            const vidStatus = document.getElementById('vid-status');
            
            if (!isRecording) {
                vidBtn.innerText = 'Starting...';
                vidBtn.disabled = true;
                fetch('/api/video/start', { 
                    method: 'POST', 
                    headers: {'Content-Type': 'application/json'}, 
                    body: JSON.stringify({fps: 5, duration: 300}) 
                }).then(r => r.json()).then(d => {
                    vidBtn.disabled = false;
                    if (d.status === 'ok') {
                        checkVideoStatus();
                    } else {
                        vidStatus.innerText = 'Error: ' + d.message;
                    }
                });
            } else {
                vidBtn.innerText = 'Stopping...';
                vidBtn.disabled = true;
                fetch('/api/video/stop', { method: 'POST' })
                .then(r => r.json()).then(d => {
                    vidBtn.disabled = false;
                    if (d.status === 'ok') {
                        vidStatus.innerText = '✅ Saved: ' + d.file + ' (Check Gallery)';
                        vidStatus.style.color = '#28a745';
                        setTimeout(() => { vidStatus.innerText = ''; vidStatus.style.color = '#dc3545'; }, 5000);
                        checkVideoStatus();
                    } else {
                        vidStatus.innerText = 'Error: ' + d.message;
                    }
                });
            }
        }
        setInterval(checkVideoStatus, 2000);
        checkVideoStatus();
    </script>
</body>
</html>"""
        await self._send_html(writer, self._with_footer(html))

    async def _serve_mjpeg_stream(self, writer):
        if not self.camera or not self.camera.is_initialized():
            await self._send_response(writer, 503, "Camera not available")
            return
        if self.frame_hub is None:
            await self._send_response(writer, 503, "Camera not available")
            return
        if self.led and hasattr(self.led, 'should_flash_on_capture') and self.led.should_flash_on_capture():
            self.led.flash(100)
        boundary = "frame"
        header = "HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=%s\r\nCache-Control: no-cache\r\nPragma: no-cache\r\n\r\n" % boundary
        try:
            writer.write(header.encode('utf-8'))
            await writer.drain()
        except Exception as e:
            log.error("Failed to send MJPEG header: %s", e)
            return
        # Frames come from the shared FrameHub (one capture per tick for
        # every client and the recorder), never from camera.capture() here.
        sub = self.frame_hub.subscribe(interval=None)
        try:
            while self._running:
                try:
                    jpeg = await asyncio.wait_for(sub.queue.get(), 2.0)
                except _TIMEOUT_ERRORS:
                    continue            # hub stalled: keep the connection open
                if not jpeg:
                    continue
                frame_header = "--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % (boundary, len(jpeg))
                writer.write(frame_header.encode('utf-8'))
                writer.write(jpeg)
                writer.write(b"\r\n")
                await writer.drain()
                del jpeg
        except Exception as e:
            log.debug("Stream client disconnected: %s", e)
        finally:
            self.frame_hub.unsubscribe(sub)

    async def _serve_snapshot(self, writer):
        if not self.camera or not self.camera.is_initialized():
            await self._send_response(writer, 503, "Camera not available")
            return
        gc.collect()
        jpeg = await self.camera.capture()
        if jpeg is None:
            await self._send_response(writer, 500, "Capture failed")
            return
        try:
            response = "HTTP/1.0 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\nCache-Control: no-cache\r\n\r\n" % len(jpeg)
            writer.write(response.encode('utf-8'))
            writer.write(jpeg)
            await writer.drain()
        except Exception as e:
            log.error("Failed to send snapshot: %s", e)
        finally:
            gc.collect()
        if self.config and self.config.get("sd.enabled", True):
            try:
                from .sd import SDManager
                sd = SDManager(mount_point=self.config.get("sd.mount_point", "/sd"), gallery_dir=self.config.get("sd.gallery_dir", "/sd/captures"))
                if sd.mount():
                    sd.save_image(jpeg, prefix="snapshot")
            except Exception as e:
                log.error("Failed to save snapshot to SD: %s", e)
        del jpeg
        gc.collect()

    async def _handle_api_snap(self, writer):
        if not self.camera or not self.camera.is_initialized():
            await self._send_json(writer, {"status": "error", "message": "camera not available"})
            return
        gc.collect()
        jpeg = await self.camera.capture()
        if jpeg is None:
            await self._send_json(writer, {"status": "error", "message": "capture failed"})
            return
        saved_path = None
        if self.config and self.config.get("sd.enabled", True):
            try:
                from .sd import SDManager
                sd = SDManager(mount_point=self.config.get("sd.mount_point", "/sd"), gallery_dir=self.config.get("sd.gallery_dir", "/sd/captures"))
                if sd.mount():
                    saved_path = sd.save_image(jpeg, prefix="snapshot")
            except Exception as e:
                log.error("Snap save failed: %s", e)
        del jpeg
        gc.collect()
        if saved_path:
            await self._send_json(writer, {"status": "saved", "file": saved_path})
        else:
            await self._send_json(writer, {"status": "error", "message": "SD save failed"})

    async def _serve_api_status(self, writer):
        await self._send_json(writer, {
            "server": "async",
            "version": VERSION,
            "build": BUILD_DATE,
            "camera_initialized": self.camera.is_initialized() if self.camera else False,
            "led_available": self.led.is_available() if self.led else False,
            "led_on": self.led.is_on() if self.led else False,
            "frame_hub": self.frame_hub.subscriber_count() if self.frame_hub else 0,
        })

    async def _serve_api_config(self, writer):
        if not self.config:
            await self._send_response(writer, 503, "Config not available")
            return
        data = self.config.as_dict()
        if not self.config.get("httpd.expose_secrets", False):
            self._strip_secrets(data)
        await self._send_json(writer, data)

    @staticmethod
    def _strip_secrets(data):
        """Blank out passwords unless httpd.expose_secrets is true."""
        try:
            if isinstance(data.get("wifi"), dict):
                if isinstance(data["wifi"].get("sta"), dict):
                    data["wifi"]["sta"]["password"] = ""
                if isinstance(data["wifi"].get("ap"), dict):
                    data["wifi"]["ap"]["password"] = ""
            if isinstance(data.get("mqtt"), dict):
                data["mqtt"]["password"] = ""
        except (KeyError, TypeError, AttributeError):
            pass
        return data

    async def _serve_api_battery(self, writer):
        if self.battery:
            await self._send_json(writer, self.battery.get_status())
        else:
            await self._send_json(writer, {"enabled": False, "voltage": None, "percentage": None, "low": False})

    async def _serve_api_diagnostics(self, writer):
        if self.diagnostics:
            await self._send_json(writer, self.diagnostics.get_all())
        else:
            await self._send_json(writer, {
                "server": "async",
                "uptime_seconds": 0, "uptime_str": "N/A",
                "ram": {"free_kb": gc.mem_free() // 1024, "percent_used": 0},
                "sd": {"mounted": False, "free_str": "N/A"},
                "wifi": {"connected": False, "rssi_str": "N/A", "ip": "N/A"}
            })

    async def _serve_api_video_status(self, writer):
        if self.video_recorder:
            await self._send_json(writer, self.video_recorder.get_status())
        else:
            await self._send_json(writer, {"is_recording": False, "filename": None, "fps": 0})

    async def _handle_api_video_start(self, writer, body):
        if not self.video_recorder:
            await self._send_json(writer, {"status": "error", "message": "Video recorder not available"})
            return
        try:
            data = json.loads(body)
            fps = int(data.get("fps", 5))
            duration = int(data.get("duration", 300))
            fps = max(1, min(10, fps))
            duration = max(5, min(300, duration))
            result = await self.video_recorder.start(fps=fps, duration=duration)
            await self._send_json(writer, result)
        except Exception as e:
            log.error("Video start error: %s", e)
            await self._send_json(writer, {"status": "error", "message": str(e)})

    async def _handle_api_video_stop(self, writer):
        if not self.video_recorder:
            await self._send_json(writer, {"status": "error", "message": "Video recorder not available"})
            return
        try:
            result = await self.video_recorder.stop()
            await self._send_json(writer, result)
        except Exception as e:
            log.error("Video stop error: %s", e)
            await self._send_json(writer, {"status": "error", "message": str(e)})

    # -- gallery ------------------------------------------------------------
    @staticmethod
    def _query(path):
        """Parse '?a=1&b=2' into a dict (minimal percent-decoding)."""
        out = {}
        if '?' not in path:
            return out
        for part in path.split('?', 1)[1].split('&'):
            if not part:
                continue
            if '=' in part:
                k, v = part.split('=', 1)
            else:
                k, v = part, ''
            if '%' in v:
                try:
                    v = v.replace('+', ' ')
                    res = ''
                    i = 0
                    while i < len(v):
                        if v[i] == '%' and i + 2 < len(v):
                            res += chr(int(v[i + 1:i + 3], 16))
                            i += 3
                        else:
                            res += v[i]
                            i += 1
                    v = res
                except ValueError:
                    pass
            out[k] = v
        return out

    @staticmethod
    def _safe_gallery_name(name):
        """Return the name if it is a plain file name inside the gallery dir,
        else None. Rejects path separators, '..' and NUL."""
        if not name or not isinstance(name, str):
            return None
        if len(name) > 128 or name.startswith('.'):
            return None
        if '/' in name or '\\' in name or '..' in name or '\x00' in name:
            return None
        return name

    def _gallery_dir(self):
        if self.video_recorder is not None and getattr(self.video_recorder, "gallery_dir", None):
            return self.video_recorder.gallery_dir
        if self.config:
            return self.config.get("sd.gallery_dir", "/sd/captures")
        return "/sd/captures"

    def _gallery_sd(self):
        """Mounted SDManager for the gallery dir, or None when unavailable."""
        try:
            from .sd import SDManager
            mount_point = self.config.get("sd.mount_point", "/sd") if self.config else "/sd"
            sd = SDManager(mount_point=mount_point, gallery_dir=self._gallery_dir())
            if sd.mount():
                return sd
        except Exception as e:
            log.error("SD mount for gallery failed: %s", e)
        return None

    @staticmethod
    def _content_type(name, download=False):
        lower = name.lower()
        if lower.endswith(".avi"):
            return "video/x-msvideo"
        if lower.endswith((".jpg", ".jpeg")):
            return "image/jpeg"
        if lower.endswith(".mjpeg") and not download:
            return "video/x-motion-jpeg"
        return "application/octet-stream"

    @staticmethod
    def _fmt_size(size):
        if size >= 1024 * 1024:
            return "%.1f MB" % (size / (1024.0 * 1024.0))
        if size >= 1024:
            return "%.1f KB" % (size / 1024.0)
        return "%d B" % size

    @staticmethod
    def _fmt_time(mtime):
        try:
            t = time.localtime(mtime)
            return "%04d-%02d-%02d %02d:%02d:%02d" % (t[0], t[1], t[2], t[3], t[4], t[5])
        except Exception:
            return "-"

    def _list_gallery(self, limit=200):
        """Newest-first [(name, size, mtime)] of media files in the gallery."""
        sd = self._gallery_sd()
        if sd is None:
            return None
        files = []
        try:
            for entry in _ilistdir(sd.gallery_dir):
                name = entry[0] if isinstance(entry, tuple) else entry.name
                if not name.lower().endswith(_GALLERY_EXTS):
                    continue
                try:
                    st = os.stat(sd.gallery_dir + "/" + name)
                except OSError:
                    continue
                files.append((name, st[6], st[8]))
        except OSError as e:
            log.error("Failed to list gallery: %s", e)
            return []
        files.sort(key=lambda f: f[2], reverse=True)
        return files[:limit]

    async def _serve_api_gallery(self, writer):
        files = self._list_gallery()
        if files is None:
            await self._send_json(writer, {"status": "error",
                                           "message": "SD card not available", "files": []})
            return
        await self._send_json(writer, {
            "dir": self._gallery_dir(),
            "count": len(files),
            "files": [{"name": n, "size": s, "mtime": m} for n, s, m in files],
        })

    async def _serve_gallery_index(self, writer):
        files = self._list_gallery()
        html = """<!DOCTYPE html>
<html>
<head>
    <title>ESP32-CAM Gallery</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f4f4f9; color: #333; }
        h1 { font-size: 22px; }
        .card { background: #fff; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 15px; }
        table { width: 100%; border-collapse: collapse; font-size: 14px; }
        th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #eee; word-break: break-all; }
        th { color: #666; font-size: 12px; text-transform: uppercase; }
        a { color: #007bff; text-decoration: none; }
        button { padding: 5px 10px; margin: 2px; cursor: pointer; border: none; border-radius: 4px; font-size: 13px; background: #007bff; color: white; }
        button.danger { background: #dc3545; }
        .note { font-size: 12px; color: #666; margin-top: 10px; }
        .warn { color: #dc3545; font-weight: bold; }
    </style>
</head>
<body>
    <h1>ESP32-CAM Gallery</h1>
    <div class="card">
        <p><a href="/">&larr; Back to Control Panel</a> &nbsp; <a href="/stream">Live Stream</a></p>
        <button onclick="location.reload()">Refresh</button>
        <button class="danger" onclick="deleteAll()">Delete All</button>
        <span id="msg"></span>
"""
        if files is None:
            html += '        <p class="warn">SD card not available.</p>\n'
        elif not files:
            html += '        <p>No files saved yet.</p>\n'
        else:
            html += """        <table>
        <tr><th>Name</th><th>Size</th><th>Date</th><th></th></tr>
"""
            for name, size, mtime in files:
                safe_name = name.replace("'", "\\'")
                if name.lower().endswith((".jpg", ".jpeg")):
                    shown = '<a href="/gallery/%s" target="_blank">%s</a>' % (name, name)
                else:
                    shown = name
                html += ('        <tr><td>%s</td><td>%s</td><td>%s</td>'
                         '<td><a href="/gallery/download?name=%s"><button>Download</button></a> '
                         '<button class="danger" onclick="del(\'%s\')">Delete</button></td></tr>\n'
                         % (shown, self._fmt_size(size), self._fmt_time(mtime), name, safe_name))
            html += '        </table>\n'
        html += """        <p class="note">.avi files play in VLC/Windows/macOS; .mjpeg files are raw frames (play with ffplay or convert with ffmpeg).</p>
    </div>
    <script>
        function del(name) {
            if (!confirm('Delete ' + name + '?')) return;
            fetch('/api/gallery/delete', { method: 'POST', headers: {'Content-Type': 'application/json'},
                                           body: JSON.stringify({name: name}) })
                .then(r => r.json()).then(d => { if (d.status !== 'ok') alert('Error: ' + (d.message || 'delete failed')); location.reload(); })
                .catch(e => alert('Error: ' + e));
        }
        function deleteAll() {
            if (!confirm('Delete ALL files in the gallery?')) return;
            fetch('/api/delete?all=1', { method: 'POST' }).then(() => location.reload());
        }
    </script>
</body>
</html>"""
        await self._send_html(writer, self._with_footer(html))

    async def _serve_gallery_file(self, writer, filename, download=True):
        """Stream one gallery file (download=attachment, else inline)."""
        name = self._safe_gallery_name(filename)
        if not name:
            await self._send_response(writer, 400, "Bad filename")
            return
        sd = self._gallery_sd()
        if sd is None:
            await self._send_response(writer, 503, "SD card not available")
            return
        filepath = sd.gallery_dir + "/" + name
        try:
            st = os.stat(filepath)
            size = st[6]
        except OSError:
            await self._send_response(writer, 404, "File not found")
            return
        if (st[0] & 0xF000) != 0x8000:
            await self._send_response(writer, 404, "Not a file")
            return
        content_type = self._content_type(name, download)
        disposition = 'attachment; filename="%s"' % name if download else "inline"
        response = ("HTTP/1.0 200 OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n"
                    "Content-Disposition: %s\r\nCache-Control: no-cache\r\n\r\n"
                    % (content_type, size, disposition))
        try:
            writer.write(response.encode('utf-8'))
            await writer.drain()
            with open(filepath, "rb") as f:
                while True:
                    chunk = f.read(4096)
                    if not chunk:
                        break
                    writer.write(chunk)
                    await writer.drain()
        except Exception as e:
            log.debug("Gallery transfer of %s ended: %s", name, e)

    def _delete_gallery_file(self, name):
        """Remove one gallery file and its .txt sidecar. Returns True if the
        media file existed."""
        sd = self._gallery_sd()
        if sd is None:
            return None
        filepath = sd.gallery_dir + "/" + name
        try:
            os.stat(filepath)
        except OSError:
            return False
        try:
            os.remove(filepath)
        except OSError:
            return False
        try:
            os.remove(sd.gallery_dir + "/" + name.rsplit(".", 1)[0] + ".txt")
        except OSError:
            pass
        return True

    async def _handle_api_gallery_delete(self, writer, body):
        try:
            data = json.loads(body) if body else {}
            name = self._safe_gallery_name(data.get("name"))
        except (ValueError, AttributeError):
            name = None
        if not name:
            await self._send_json(writer, {"status": "error", "message": "Invalid file name"})
            return
        try:
            deleted = self._delete_gallery_file(name)
        except Exception as e:
            log.error("Gallery delete failed: %s", e)
            await self._send_json(writer, {"status": "error", "message": str(e)})
            return
        if deleted is None:
            await self._send_json(writer, {"status": "error", "message": "SD card not available"})
        elif deleted:
            log.info("Deleted gallery file %s", name)
            await self._send_json(writer, {"status": "ok", "deleted": name})
        else:
            await self._send_json(writer, {"status": "error", "message": "File not found"})

    async def _handle_api_delete(self, writer, path):
        """Legacy endpoint: POST /api/delete?file=NAME or ?all=1 (HTML reply)."""
        filename = None
        delete_all = False
        if '?' in path:
            query = self._query(path)
            filename = query.get('file')
            delete_all = query.get('all') == '1'
        try:
            if delete_all:
                files = self._list_gallery(limit=100000)
                if files is None:
                    await self._send_response(writer, 503, "SD card not available")
                    return
                count = 0
                for name, _size, _mtime in files:
                    if self._delete_gallery_file(name):
                        count += 1
                html = "<html><body><h1>Success</h1><p>Deleted %d files.</p><p><a href='/gallery'>Back to Gallery</a></p></body></html>" % count
                await self._send_html(writer, html)
            elif filename:
                deleted = self._delete_gallery_file(self._safe_gallery_name(filename) or "")
                if deleted is None:
                    await self._send_response(writer, 503, "SD card not available")
                elif deleted:
                    html = "<html><body><h1>Success</h1><p>Deleted %s</p><p><a href='/gallery'>Back to Gallery</a></p></body></html>" % filename
                    await self._send_html(html)
                else:
                    await self._send_response(writer, 404, "File not found")
            else:
                await self._send_response(writer, 400, "No file specified")
        except Exception as e:
            await self._send_response(writer, 500, "Error: %s" % e)

    async def _handle_api_led(self, writer, body):
        if not self.led:
            await self._send_response(writer, 503, "LED not available")
            return
        try:
            data = json.loads(body)
            action = data.get('action', '')
            if action == 'on': self.led.on()
            elif action == 'off': self.led.off()
            elif action == 'flash': self.led.flash(100)
            elif action == 'blink': self.led.blink(3)
            else:
                await self._send_response(writer, 400, "Invalid action")
                return
            await self._send_json(writer, {"status": "ok", "action": action})
        except Exception as e:
            log.error("LED API error: %s", e)
            await self._send_response(writer, 400, "Invalid request")

    async def _handle_api_config_update(self, writer, body):
        if not self.config:
            await self._send_response(writer, 503, "Config not available")
            return
        try:
            data = json.loads(body)
            for key, value in data.items():
                self.config.set(key, value)
            self.config.save()
            await self._send_json(writer, {"status": "ok"})
        except Exception as e:
            log.error("Config update error: %s", e)
            await self._send_response(writer, 400, "Invalid request")

    async def _handle_api_settings_save(self, writer, body):
        import machine  # local: keeps this module importable on a host
        try:
            data = json.loads(body)
            self._merge_settings(data)
            await self._send_json(writer, {"status": "ok", "message": "Rebooting"})
            await asyncio.sleep(1)
            machine.reset()
        except Exception as e:
            log.error("Settings save error: %s", e)
            await self._send_json(writer, {"status": "error", "message": str(e)})

    def _merge_settings(self, update):
        """
        Deep-merge the posted settings over the existing /config.json and
        save. The old version REPLACED the whole file with the browser's
        payload, silently force-enabling webhook and MQTT and randomizing
        the MQTT client id on every save. Now only the fields the settings
        page actually sends change, and an empty WiFi password field keeps
        the stored password.
        """
        from .config import _deep_merge
        existing = {}
        try:
            with open('/config.json', 'r') as f:
                existing = json.load(f)
        except Exception:
            pass
        try:
            sta = update.get('wifi', {}).get('sta', {})
            if not sta.get('password'):
                old = existing.get('wifi', {}).get('sta', {}).get('password', '')
                if old:
                    sta['password'] = old
        except AttributeError:
            pass
        merged = _deep_merge(existing, update)
        with open('/config.json', 'w') as f:
            json.dump(merged, f)
        return merged

    async def _handle_api_reboot(self, writer):
        import machine  # local: keeps this module importable on a host
        await self._send_json(writer, {"status": "ok", "message": "Rebooting"})
        await asyncio.sleep(1)
        machine.reset()

    async def _handle_api_upload(self, writer, headers, body):
        gc.collect()
        # Reject oversized uploads early (RAM safety). Code files should be
        # pushed with Thonny/mpremote anyway; this endpoint is for
        # config.json-sized files.
        if len(body) > 65536:
            await self._send_json(writer, {"status": "error", "message": "File too large (limit 64 KB); use Thonny/mpremote for code"})
            return
        boundary = None
        content_type = headers.get('content-type', '')
        if 'boundary=' in content_type:
            boundary = content_type.split('boundary=', 1)[1].strip()
        if not boundary:
            await self._send_json(writer, {"status": "error", "message": "Invalid upload format"})
            return
        filename, file_bytes = self._parse_multipart(body, boundary.encode('utf-8'))
        if not filename or file_bytes is None:
            await self._send_json(writer, {"status": "error", "message": "Failed to parse file"})
            return
        # Sanitize: only a bare filename, written to /
        safe = filename.replace('\\', '/').split('/')[-1]
        if not safe or safe.startswith('.') or '..' in safe or '/' in safe:
            await self._send_json(writer, {"status": "error", "message": "Invalid filename"})
            return
        filepath = "/" + safe
        try:
            with open(filepath, "wb") as f:   # binary mode: no corrupt JPEGs
                f.write(file_bytes)
            log.info("OTA Upload: Saved %s (%d bytes)", filepath, len(file_bytes))
            await self._send_json(writer, {"status": "ok", "filename": safe})
        except Exception as e:
            await self._send_json(writer, {"status": "error", "message": str(e)})

    @staticmethod
    def _parse_multipart(body, boundary):
        """
        Parse a single-file multipart/form-data body entirely in bytes.

        The old version decoded the body as latin-1 and wrote it back in
        text mode (corrupting every binary upload) and raised
        UnboundLocalError when the filename header was missing.

        Returns (filename, file_bytes) or (None, None).
        """
        sep = b"--" + boundary
        end = body.find(b"\r\n" + sep)
        if end == -1:
            end = len(body)
        part = body[:end]
        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            return None, None
        headers_bytes = part[:header_end]
        file_bytes = part[header_end + 4:]
        filename = None
        for line in headers_bytes.split(b"\r\n"):
            try:
                line_str = line.decode('utf-8')
            except Exception:
                line_str = line.decode('latin-1')
            if line_str.lower().startswith('content-disposition'):
                for token in line_str.split(';'):
                    token = token.strip()
                    if token.startswith('filename='):
                        filename = token[len('filename='):].strip('"')
        return filename, file_bytes

    async def _send_response(self, writer, status_code, message):
        status_messages = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 500: "Internal Server Error", 501: "Not Implemented", 503: "Service Unavailable"}
        status_text = status_messages.get(status_code, "Error")
        # Content-Length must count UTF-8 BYTES, not characters: these pages
        # contain emoji, so len(str) truncated the tail of every response.
        body = message.encode('utf-8')
        response = "HTTP/1.0 %d %s\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n" % (status_code, status_text, len(body))
        try:
            writer.write(response.encode('utf-8') + body)
            await writer.drain()
        except Exception:
            pass

    @staticmethod
    def _with_footer(html):
        """Add the version footer to a page (no-op if </body> is missing)."""
        if "</body>" in html:
            return html.replace("</body>", _FOOTER_HTML + "</body>")
        return html

    async def _send_html(self, writer, html):
        body = html.encode('utf-8')
        response = "HTTP/1.0 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %d\r\n\r\n" % len(body)
        try:
            writer.write(response.encode('utf-8') + body)
            await writer.drain()
        except Exception:
            pass

    async def _send_json(self, writer, data):
        body = json.dumps(data).encode('utf-8')
        response = "HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
        try:
            writer.write(response.encode('utf-8') + body)
            await writer.drain()
        except Exception:
            pass