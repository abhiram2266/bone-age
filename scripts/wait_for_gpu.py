"""Exit once no Ollama model has been loaded for QUIET seconds. Only watches; stops nothing."""
import subprocess
import time

QUIET, POLL = 600, 30


def model_loaded():
    r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, errors="replace")
    if r.returncode or len(r.stdout) < 500:
        return True  # cannot tell, so assume busy
    out = r.stdout.lower()
    return "llama-server.exe" in out or "ollama_llama_server.exe" in out


last_busy, was = time.monotonic(), None
while time.monotonic() - last_busy < QUIET:
    busy = model_loaded()
    if busy:
        last_busy = time.monotonic()
    if busy != was:
        print(time.strftime("%H:%M:%S"), "model loaded" if busy else "model unloaded, waiting for 10 quiet minutes", flush=True)
        was = busy
    time.sleep(POLL)
print(time.strftime("%H:%M:%S"), "GPU FREE", flush=True)
