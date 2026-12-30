# Running a server

The engine can run on one computer and be used from others, by the Pixelago app, a browser or
[your own client](protocol.md). This page assumes you can already [run it](../README.md#run-it).

You don't have to build it. The app's
[Linux tar.gz](https://github.com/tjpa/pixelago/releases/latest) has the engine in
`usr/lib/pixelago/engine/`, and the browser version of the app in
`usr/lib/pixelago/web/`.

## Use it from other computers

**1. Listen beyond this computer.** Add `--listen 0.0.0.0:8190`.

**2. Get the access token.** The engine makes one the first time it listens beyond its own computer, and keeps it in
`.token` in the graphs folder. Other computers can do nothing without it. Connections from the engine's own computer
don't need it.

**3. Encrypt the connection.** Do one of these, or the token and your images cross the network in the open:

- Give the engine a certificate for the name the other computers use: `--tls-cert <cert.pem> --tls-key <key.pem>`.
  Clients then connect with `wss://` or `https://`. The engine picks up a renewed certificate without a restart. The
  desktop app accepts certificates from public authorities, not self-signed ones.
- Or use a VPN that encrypts, and connect with `ws://`.

**4. Connect.** In the app, open **Preferences > Engine**, then enter the address (such as
`wss://studio.example.com:8190`) and the token. For browsers, start the engine with `--web <folder>`, where the folder
is the browser version of the app, and open `https://studio.example.com:8190/`.

### If the token leaks

Replace it. Restart the engine with `--new-token`, or use **Preferences > Engine** in an app on the engine's own
computer. Everyone using the old token is disconnected.

### Behind a proxy

If a proxy on the engine's computer passes connections on, add `--require-token`. Otherwise those connections look
local, and local connections don't need the token. [The protocol](protocol.md#behind-a-proxy) has more on this.

## Options

| Option | What it does |
| --- | --- |
| `--models <folder>` | the models folder (required) |
| `--out <folder>` | where images and the run history are kept (required) |
| `--input <folder>` | input images (default `input`) |
| `--graphs <folder>` | saved workflows and the token (default `graphs`) |
| `--web <folder>` | a web app to serve on the same port; without it there's only a page that says the engine is running |
| `--listen <address>` | default `127.0.0.1:8190`, this computer only |
| `--token <file>` | use the token in this file instead of one the engine makes |
| `--new-token` | make a new token |
| `--require-token` | ask for the token on this computer too |
| `--tls-cert`, `--tls-key` | the certificate and its key, as PEM files |
| `--resume-queue` | after a restart, go on with the jobs that were waiting; without it they wait until someone resumes the queue |
| `--budget-mb <MB>` | GPU memory the models may use (default: worked out from what's free) |
| `--exit-with-parent` | stop when the program that started the engine stops |

`pixelago-server --check-driver` says whether there's a driver the engine can use, then exits.

## Several people, several engines

One engine runs one job at a time. Everyone connected to it shares its queue, history, models and workflows, and
anyone with the token can use all of them. There are no separate user accounts, so share a token only with people you
trust with all of that.

To use several GPUs, run an engine for each, with its own `--listen` port and its own folders for `--out` and
`--graphs`. Set `CUDA_VISIBLE_DEVICES` to choose the GPU for each.

## Memory

- **Idle:** the engine uses no GPU memory until its first job. After a job, it keeps the models loaded for the next.
  A client can ask it to unload them, now or after a time without jobs.
- **GPU memory:** a model that doesn't fit is streamed in pieces from RAM as it runs. This is slower, and the image
  is the same.
- **RAM:** the engine leaves the system 5% of its RAM, and at least 2 GB. Models that don't fit in the rest are read
  from disk as they run. `PIXELAGO_RAM_RESERVE_MB` changes how much is left.

## When something goes wrong

If the engine stops, by a crash or a restart, the jobs that were waiting are still there when it starts again, and the
one that was running is first. The queue is paused until someone resumes it in the app. For a server that nobody
watches, add `--resume-queue`: it goes on by itself, and a job that has stopped the engine twice is marked as failed.

If a job fails, the client gets the reason and the engine carries on with the next one. That includes a missing or
unusable driver: the job says so, and the next one tries again.

The first job after an update can take a few minutes, while the engine compiles its GPU code. The result is cached.
