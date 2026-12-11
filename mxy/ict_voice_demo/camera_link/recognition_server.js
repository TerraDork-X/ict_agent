const {spawn} = require('node:child_process');
let busy = false;
const http = require('node:http');
const fs = require('node:fs');
const page = fs.readFileSync(__dirname + '/index.html');
http.createServer((req, res) => {
  const reply = (status, type, body) => {
    res.writeHead(status, {'Content-Type': type, 'Cache-Control': 'no-store'});
    res.end(body);
  };
  if (req.method === 'GET' && req.url === '/') return reply(200, 'text/html; charset=utf-8', page);
  if (req.method !== 'POST' || req.url !== '/frame') return reply(404, 'text/plain', 'Not found');
  let bytes = 0;
  const chunks = [];
  req.on('data', chunk => {
    bytes += chunk.length;
    if (bytes > 8 * 1024 * 1024) {
      reply(413, 'text/plain', 'Image too large');
      req.destroy();
    } else chunks.push(chunk);
  });
  req.on('end', () => {
    const data = Buffer.concat(chunks);
    if (data[0] !== 255 || data[1] !== 216 || data[2] !== 255)
      return reply(415, 'text/plain', 'JPEG required');
    if (busy) return reply(429, 'text/plain', 'Busy');
    busy = true;
    const worker = spawn(process.env.ICT_PYTHON, [__dirname+'/recognize.py'], {windowsHide:true, timeout:25000});
    let output = '';
    worker.stdin.on('error', () => {});
    worker.stdout.on('data', block => output += block);
    worker.stderr.resume();
    worker.on('error', () => {});
    worker.on('close', code => {
      busy = false;
      if (code !== 0) return reply(503, 'text/plain', 'Recognition unavailable');
      try {
        reply(200, 'application/json', JSON.stringify({bytes:data.length,...JSON.parse(output)}));
      } catch {
        reply(503, 'text/plain', 'Invalid inference result');
      }
    });
    worker.stdin.end(data);
  });
}).listen(8767, '0.0.0.0');
