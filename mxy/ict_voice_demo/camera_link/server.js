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
    reply(200, 'application/json', JSON.stringify({bytes: data.length}));
  });
}).listen(8766, '0.0.0.0');
