import { defineConfig } from 'vite';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { spawn } from 'node:child_process';
import net from 'node:net';

function isPortListening(port, host = '127.0.0.1') {
  return new Promise((resolve) => {
    const sock = new net.Socket();
    sock.setTimeout(400);
    sock.once('connect', () => {
      sock.destroy();
      resolve(true);
    });
    sock.once('error', () => {
      sock.destroy();
      resolve(false);
    });
    sock.once('timeout', () => {
      sock.destroy();
      resolve(false);
    });
    sock.connect(port, host);
  });
}

function pythonAiBackendPlugin() {
  let pyProc = null;
  return {
    name: 'namma-space-python-ai-backend',
    async configureServer() {
      if (pyProc) return;
      const alreadyUp = await isPortListening(8000, '127.0.0.1');
      if (alreadyUp) {
        console.log('[Vite] Python AI Backend already listening on http://127.0.0.1:8000');
        return;
      }
      const pyCmd = process.platform === 'win32' ? 'python' : 'python3';
      console.log(`[Vite] Starting Namma Space Python AI Backend (${pyCmd} pipeline/server.py)...`);
      pyProc = spawn(pyCmd, ['pipeline/server.py'], {
        stdio: 'inherit',
        windowsHide: true,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' }
      });
      pyProc.on('error', (err) => {
        console.warn('[Vite] Python backend could not auto-start (browser SLAM fallback remains active):', err.message);
      });
      process.on('exit', () => {
        if (pyProc) pyProc.kill();
      });
    }
  };
}

const useHttps = process.env.VITE_HTTPS === 'true';

export default defineConfig({
  base: './',
  plugins: [...(useHttps ? [basicSsl()] : []), pythonAiBackendPlugin()],
  server: {
    port: 5173,
    host: true,
    https: useHttps,
    open: false,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        timeout: 45000,
        proxyTimeout: 45000,
        configure: (proxy) => {
          // Suppress noisy ETIMEDOUT / ECONNREFUSED console spam if Python backend is warming up or offline
          proxy.on('error', (_err, req, res) => {
            if (!res || res.headersSent) return;
            const url = req?.url || '';
            if (url.startsWith('/api/progress')) {
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(
                JSON.stringify({
                  percent: 50,
                  stage: 'Browser 3D SLAM Engine Active',
                  detail: 'Reconstructing 3D structure locally in browser...',
                  fallback: true
                })
              );
            } else {
              res.writeHead(503, { 'Content-Type': 'application/json' });
              res.end(
                JSON.stringify({
                  status: 'offline',
                  fallback: true,
                  message: 'Python backend warming up or offline; using in-browser 3D SLAM engine.'
                })
              );
            }
          });
        }
      }
    }
  },
  build: {
    target: 'esnext',
    outDir: 'dist',
    chunkSizeWarningLimit: 800
  }
});
