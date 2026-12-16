"""Talks to the league server (standard library only). Used by trainers and referees."""

import hashlib
import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request


class LeagueError(Exception):
    pass


class LeagueClient:
    """`game_version` is sent with every call: a server running another version of the game refuses
    (409), so old code on a machine can't pollute a league. `fixed` are the built-in opponents
    (like "random" or "scripted") that have no file: download() passes them through."""

    def __init__(self, url, token, cache_dir, game_version, fixed=("random",), ext=".pt", timeout=20):
        self.url = url.rstrip("/")
        if "://" not in self.url:
            self.url = "http://" + self.url
        self.token = token
        self.game_version = game_version
        self.fixed = tuple(fixed)
        self.ext = ext
        self.cache_root = cache_dir
        self.cache_dir = None  # set by config(): one cache folder per league
        self.timeout = timeout

    def _request(self, path, data=None, ctype="application/json", headers=None, want_headers=False):
        req = urllib.request.Request(self.url + path, data=data)
        req.add_header("X-League-Token", self.token)
        req.add_header("X-Game-Version", str(self.game_version))
        if data is not None:
            req.add_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = r.read()
                return (body, r.headers) if want_headers else body
        except http.client.IncompleteRead as e:   # the connection dropped partway through
            raise LeagueError("download from %s cut short (%d bytes arrived)" % (self.url, len(e.partial)))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise LeagueError("server said %d: %s" % (e.code, detail))
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            raise LeagueError("can't reach the league server at %s (%s)" % (self.url, e))

    def get_json(self, path, **params):
        if params:
            path += "?" + urllib.parse.urlencode(params)
        return json.loads(self._request(path))

    def config(self, wait=True):
        """Game settings for this league. With wait=True, keeps retrying."""
        while True:
            try:
                cfg = self.get_json("/config")
                self.cache_dir = os.path.join(self.cache_root, cfg.get("league_id", "default"))
                os.makedirs(self.cache_dir, exist_ok=True)
                return cfg
            except LeagueError as e:
                if not wait or "403" in str(e) or "409" in str(e):
                    raise
                print("Waiting for the league server: %s" % e, flush=True)
                time.sleep(15)

    def opponent(self, agent, role, progress=None):
        """Next practice opponent (None = self-play). `progress` (latest training numbers) is
        passed along for the league page."""
        extra = {"p_" + k: v for k, v in (progress or {}).items()}
        return self.get_json("/opponent", agent=agent, role=role, **extra)["id"]

    def match(self, referee=None):
        return self.get_json("/match", **({"referee": referee} if referee else {}))

    def status(self):
        return self.get_json("/status")

    def download(self, sid):
        """Path to a local copy of a snapshot (built-in opponents pass through)."""
        if sid in self.fixed:
            return sid
        if self.cache_dir is None:
            self.config()
        path = os.path.join(self.cache_dir, sid + self.ext)
        if not os.path.exists(path):
            data, headers = self._request("/snapshot/" + urllib.parse.quote(sid), want_headers=True)
            want = headers.get("X-Sha256")
            if want and hashlib.sha256(data).hexdigest() != want:
                raise LeagueError("snapshot %s arrived damaged (checksum doesn't match): not kept" % sid)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
        return path

    def upload(self, path, agent, run, role, update, steps):
        with open(path, "rb") as f:
            data = f.read()
        q = urllib.parse.urlencode({"agent": agent, "run": run, "role": role,
                                    "update": update, "steps": steps})
        # the server checks the length and this checksum, and refuses a snapshot that arrived damaged
        return json.loads(self._request("/snapshot?" + q, data, "application/octet-stream",
                                        {"X-Sha256": hashlib.sha256(data).hexdigest()}))["id"]

    def result(self, match_id, win_a, win_b, draw, referee, by_size=None):
        """Report a match. Safe to repeat: the server counts each match once. Returns "accepted" or
        "duplicate"; raises LeagueError if the match expired or is unknown (410, e.g. the server
        restarted) or the report doesn't fit the assignment (400)."""
        body = json.dumps({"match_id": match_id, "win_a": win_a, "win_b": win_b,
                           "draw": draw, "referee": referee, "by_size": by_size or {}}).encode()
        return json.loads(self._request("/result", body))["status"]


class IslandClient(LeagueClient):
    """Talks to the island server (islands.py). One per island process:

        c = IslandClient(url, token, cache_dir, GAME_VERSION)
        a = c.island("mini01", {"gen": 12, "pop": 400})   # place, climate, neighbors (every generation)
        c.emigrate("mini01", 12, data)                    # bytes of this island's emigrants
        for p in c.immigrants("mini01", since):           # neighbors' packets, oldest first
            since = p["id"]; mix_in(p["data"])
        c.save_checkpoint("mini01", 12, data); c.load_checkpoint("mini01")
    """

    def __init__(self, url, token, cache_dir, game_version, timeout=20):
        super().__init__(url, token, cache_dir, game_version, fixed=(), ext=".bin", timeout=timeout)

    def island(self, name, progress=None, wait=True):
        """Check in (with the latest numbers for the page) and get this island's assignment:
        {"island", "position", "count", "run_id", "climate", "neighbors", "fields"}. With wait=True
        keeps retrying while the server can't be reached (not on a bad token, version or name)."""
        extra = {"p_" + k: v for k, v in (progress or {}).items()}
        while True:
            try:
                return self.get_json("/island", island=name, **extra)
            except LeagueError as e:
                if not wait or any(c in str(e) for c in ("400", "403", "409")):
                    raise
                print("Waiting for the island server: %s" % e, flush=True)
                time.sleep(15)

    def _post(self, path, name, generation, data):
        q = urllib.parse.urlencode({"island": name, "generation": int(generation)})
        return json.loads(self._request("%s?%s" % (path, q), data, "application/octet-stream",
                                        {"X-Sha256": hashlib.sha256(data).hexdigest()}))

    def _get_bytes(self, path):
        data, headers = self._request(path, want_headers=True)
        want = headers.get("X-Sha256")
        if want and hashlib.sha256(data).hexdigest() != want:
            raise LeagueError("%s arrived damaged (checksum doesn't match)" % path)
        return data, headers

    def emigrate(self, name, generation, data):
        """Send this island's emigrants (bytes). Returns the packet id."""
        return self._post("/emigrants", name, generation, data)["id"]

    def immigrants(self, name, since=0):
        """Packets the neighbors sent with an id above `since`, oldest first, each a dict with
        "id", "island" (who sent it), "generation" and "data" (bytes). A packet deleted between
        listing and download (replaced by newer ones) is skipped."""
        out = []
        for meta in self.get_json("/immigrants", island=name, since=int(since)):
            try:
                data, _ = self._get_bytes("/packet/%d" % meta["id"])
            except LeagueError as e:
                if "404" in str(e):
                    continue
                raise
            out.append(dict(meta, data=data))
        return out

    def save_checkpoint(self, name, generation, data):
        return self._post("/checkpoint", name, generation, data)["generation"]

    def load_checkpoint(self, name):
        """(generation, bytes) of the island's newest checkpoint on the server, or None."""
        try:
            data, headers = self._get_bytes("/checkpoint/" + urllib.parse.quote(name))
        except LeagueError as e:
            if "404" in str(e):
                return None
            raise
        return int(headers.get("X-Generation", 0)), data
