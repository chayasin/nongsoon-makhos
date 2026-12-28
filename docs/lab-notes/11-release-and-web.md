# 11. V0.2 documents, and a web app several people can use

- **Question:** Can several people use the web page of the Python engine at once?
- **Answer:** Yes: one game per visitor, searches one at a time in a process of their own.
- **Status:** in use on a PC only; the public website is another page
- **Topic:** Web app
- **Code:** `makhos/web/`
- **Search:** FastAPI, uvicorn, server, API, limits, เว็บ

## Do
1. The API keeps one global game, so two visitors would share a board. Give every visitor their own game, with limits on
   the number of games, idle time, request size and search nodes, since anyone may call it. Searches share one engine: queue them fairly.
2. Make the page work when it is served from the same address as the API, and pleasant on a phone. Say clearly that the opponent is an AI.
3. Serve only the web files. `.env`, `data/`, `models/` and source code must never be reachable. Do not open `.env`.
4. Write the v0.2 changelog and bring README, workflow and architecture up to date with what exists now. Quote only measured results from `docs/lab-notes/`.
5. Describe how it could be put online, with needs and rough cost. Do not deploy, publish, commit or push anything.

## Log

**Status: done (2026-12-24).** Not deployed, published or committed.

### Decisions
- **One game per visitor:** random key in an HttpOnly, SameSite cookie, game in memory (`api/games.py`). 500 games, 30 per address, 2 hours idle.
  An address over its limit loses its own oldest game, so it cannot push out others. Two tabs of one browser share a game.
- **Search in its own process** (`api/search.py`), one at a time, first come first served, one per game, 5 per address, 20 in all.
  In the server process the compiled search would hold Python's global lock and stall every visitor. A crashed process is replaced;
  it ends by itself if the server is killed.
- Limits: 500,000 nodes (was 5,000,000), 400 simulations, 4,096 byte bodies within 10 s (`api/limits.py`). `model_name` was put into a file path
  unchecked; now it must be in the `/models` list.
- **Files:** exact names from a list made at the start. No request text reaches the file system. CORS, `/docs` and the Google font are gone.
- Restarting during a search discards its answer. `player` in `/ai-move` stops the AI from moving for the visitor.
- Temperature must be 0 to 5, `c_puct` 0 to 20. Requests without a cookie get 404 on `/move` and `/ai-move`.

### Tested
- `python -m pytest tests/test_web.py`: 49 pass, about 30 s. `python -m pytest tests/test_styles.py -k api`: passes, file unchanged.
  The rest of the test suite was not run, to spare the CPU.
- Real uvicorn on a free 127.0.0.1 port, temporary scripts (not kept in the project), on the busy PC:
  - Startup 18.8 s. Two visitors played full games at once, Trickster at 500,000 and Explorer at 50,000 nodes. Each board matched its own moves.
    Longest waits 4.8 s and 4.5 s, including the queue. A third visitor asking for `/state` meanwhile: median 1.5 ms, longest 9.6 ms (1,599 requests).
  - 8 visitors from one address at once: 5 answered, 3 got 503 with `Retry-After` (the page tries again by itself).
  - Same game asked twice: 200 and 409. Restart during a search: board stays new.
  - 17 raw requests for other files (`/../.env`, encoded, backslash, drive letter and `::$DATA` forms): all refused.
    `.env` was never opened; only the refusal was checked.
  - Slow upload cut off after 10 s (408), 20 KB chunked upload refused (413).
  - Behind a pretended proxy: the last forwarded address is used, and the cookie becomes secure with HTTPS.
  - Memory 786 MB (server 90, search 696). Server killed hard: no process left.
- Headless Chrome with its own profile, a 360-pixel touch screen and a desktop window playing at once: both games finished, no sideways scrolling,
  no console errors, no requests to other sites. The page recovered from a server restart and said that the earlier game had ended.
- Network moves map to the same path as `MakhosEnv.step` on 647 random positions.

### Not tested or doubtful
- No real phone, Safari or Firefox, screen reader, Linux host, real tunnel or proxy, or long load test.
- Up to 5 searches from one address can keep the queue busy; many addresses together can fill it. A request limit in the proxy is needed for a public site.
- Games are lost when the server restarts. Difficulty names are still guesses.
- Hosting prices came from the providers' pages on 2026-12-24.
- `docs/pipeline_flow.md` still describes v0.1 (not owned here); the README says so.

### Requests
- **`requirements.txt`:** add `httpx` (needed by the server tests), and update the pinned web packages before going online.
- When `net_v3`, a new search or new styles become the default, update the numbers and file names in `README.md`, `CHANGELOG.md` and `docs/engineering/architecture.md`.
- **`docs/lab-notes/README.md`:** set task 11 to done.
- Licence: MIT, chosen by the owner.
