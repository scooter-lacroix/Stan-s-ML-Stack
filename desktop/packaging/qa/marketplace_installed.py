"""One opt-in HTTPS metadata check in an already-owned ordinary AppImage.

Only fixed UI controls are used. No install/download/review control, payload,
credential, proxy, trust change or retry. External status is separate from
the deterministic installed evidence. Public receipts omit raw widget text.
"""
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import re
import stat
from struct import Struct

from models_installed import APP_ID, expect_empty, private_parent, role_set

QUERY = "Qwen2.5-0.5B-Instruct-GGUF"
REPO = "bartowski/" + QUERY
REVISION = "41ba88dbac95fed2528c92514c131d73eb5a174b"
CONTRACT_VERSION = 2
BINDING_VERSION = 1
ARCHIVE_DIGEST = re.compile(r"[0-9a-f]{64}")
FILTER_LABEL = "Show only managed variants within the estimate"
VARIANTS = (
    ("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", 397_808_192,
     "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"),
    ("Qwen2.5-0.5B-Instruct-Q8_0.gguf", 531_068_480,
     "25130a98aa782284a7dabea0c23245b2fd371ed47244e79d78b8ec23245fdf96"),
)
INSTANCE_SOURCE = re.compile(r"[0-9a-f]{40}")
CAPACITY_SUFFIX = " A GGUF candidate still needs the pinned runtime and a successful load. This does not test either."
CAPACITY_UNKNOWN = "A reliable local memory allowance was not available. No variant is recommended from a capacity guess."
BYTES = r"([0-9]{1,12}(?:\.[0-9]{1,2})?) (B|KiB|MiB|GiB|TiB)"
CAPACITY_PATTERNS = (
    ("hostAvailable", rf"Estimated available host RAM was {BYTES}\. Cgroup headroom was not included\."),
    ("systemAndProcessLimit", rf"The lower of estimated available host RAM and visible cgroup headroom was {BYTES}\."),
)
EVENT = Struct("=iIII")
# CREATE/DELETE/MOVE, plus any lost watch/overflow means no absence proof.
MUTATION = 0x00000100 | 0x00000200 | 0x00000040 | 0x00000080
LOST = 0x00000400 | 0x00000800 | 0x00002000 | 0x00004000 | 0x00008000


def selected_source(requested, actual, package, mode):
    return (package == "appimage" and mode == "same-sha" and requested == actual
            and isinstance(actual, str) and bool(INSTANCE_SOURCE.fullmatch(actual)))


def verified_models(report):
    """Only the genuine deterministic native storage result can admit a search."""
    wanted = {
        "schema": 1, "status": "verified", "menu": "owned-native-input",
        "storageScope": "private-native-linux-xdg-data", "expectedStoreReadRefused": True,
        "recoveredEmptyCount": 0, "storeCreatedOnRead": False,
        "marketplace": "form-present-no-search-submitted", "modelDownload": False,
        "selectedWslTested": False, "inference": False,
    }
    return isinstance(report, dict) and all(
        type(report.get(key)) is type(value) and report.get(key) == value
        for key, value in wanted.items()
    )


def standalone_markers(body, expected):
    # For future approvals, the exact two ordered markers must be the first
    # two body lines, followed by a blank line. No Markdown inference.
    lines = body.replace("\r\n", "\n").split("\n", 3)
    return lines[:3] == [*expected, ""] and all(body.count(line) == 1 for line in expected)


def owner_event(env, event, source):
    """Mirrors the owner workflow conditions; exact SHA is not approval by itself."""
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "pull_request"
            or env.get("GITHUB_RUN_ATTEMPT") != "1" or env.get("GITHUB_SHA") != source
            or not isinstance(source, str) or not INSTANCE_SOURCE.fullmatch(source) or not isinstance(event, dict)
            or event.get("action") != "synchronize"):
        return False
    owner, repo = env.get("GITHUB_REPOSITORY_OWNER"), env.get("GITHUB_REPOSITORY")
    if (not owner or not repo or repo.split("/", 1)[0] != owner
            or env.get("GITHUB_ACTOR") != owner or env.get("GITHUB_TRIGGERING_ACTOR") != owner):
        return False

    def value(parent, *path):
        for key in path:
            if not isinstance(parent, dict):
                return None
            parent = parent.get(key)
        return parent

    def same_repository(repository):
        return value(repository, "full_name") == repo and value(repository, "owner", "login") == owner

    pull = event.get("pull_request")
    if (value(event, "sender", "login") != owner or value(pull, "user", "login") != owner
            or not all(same_repository(candidate) for candidate in
                       (event.get("repository"), value(pull, "base", "repo"), value(pull, "head", "repo")))):
        return False
    head_sha, body = value(pull, "head", "sha"), value(pull, "body")
    if not isinstance(head_sha, str) or not INSTANCE_SOURCE.fullmatch(head_sha) or not isinstance(body, str):
        return False
    # GitHub checks out the exact merge commit; owner authorizes its exact
    # reviewed PR head in both markers. Head and merge commit can differ.
    return standalone_markers(body, (f"Qualify installed host operations at {head_sha}.",
                                    f"Qualify public Marketplace metadata without weights at {head_sha}."))


def claim_once(env, require):
    """One invocation per approved workflow run, not one per output pathname."""
    home = Path(env.get("RUNNER_TEMP", ""))
    run_id = env.get("GITHUB_RUN_ID", "")
    require(bool(re.fullmatch(r"[1-9][0-9]{0,19}", run_id)) and home.is_absolute()
            and home.resolve(strict=True) == home, "market-run-identity-invalid")
    identity = home.lstat()
    require(stat.S_ISDIR(identity.st_mode) and identity.st_uid == os.geteuid()
            and not identity.st_mode & 0o022, "market-run-directory-not-private")
    try:
        fd = os.open(home / f"rusty-marketplace-claim-{run_id}", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        require(False, "market-owner-opt-in-already-consumed")
    else:
        os.close(fd)


def bind_source(options, digest):
    return {"schema": BINDING_VERSION, "source": options.package_source, "artifactSha256": digest,
            "purpose": "appimage-native-public-metadata-only"}


def read_binding(stream, options, require):
    raw = stream.read(513)
    try:
        value = json.loads(raw) if 0 < len(raw) <= 512 else None
    except (ValueError, UnicodeError):
        value = None
    digest = value.get("artifactSha256") if isinstance(value, dict) else None
    require(isinstance(digest, str) and bool(ARCHIVE_DIGEST.fullmatch(digest))
            and type(value.get("schema")) is int and value == bind_source(options, digest),
            "market-parent-binding-invalid")
    return digest


class SearchAdmission:
    """Local one-shot edge: no proof, duplicate or canceled click is retried."""

    def __init__(self, cancelled, attest, require):
        self.cancelled, self.attest, self.require = cancelled, attest, require
        self.started = False

    def __call__(self, recheck=None):
        self.require(not self.started, "market-search-already-admitted")
        self.require(not self.cancelled(), "market-qualification-canceled")
        self.attest()
        self.require(not self.cancelled(), "market-qualification-canceled")
        if recheck is not None:
            recheck()
        self.require(not self.cancelled(), "market-qualification-canceled")
        self.started = True


def ubuntu_26(os_release):
    values = {}
    for line in os_release.splitlines():
        match = re.fullmatch(r'(ID|VERSION_ID)=(?:"([^"]+)"|([A-Za-z0-9.]+))', line)
        if match:
            key, quoted, plain = match.groups()
            if key in values:
                return False
            values[key] = quoted or plain
    return values == {"ID": "ubuntu", "VERSION_ID": "26.04"}


def capacity_receipt(text):
    if not text.endswith(CAPACITY_SUFFIX):
        return None
    lead = text.removesuffix(CAPACITY_SUFFIX)
    if lead == CAPACITY_UNKNOWN:
        return {"basis": "unavailable", "displayedAmount": None, "unit": None}
    for basis, pattern in CAPACITY_PATTERNS:
        match = re.fullmatch(pattern, lead)
        if match:
            return {"basis": basis, "displayedAmount": match[1], "unit": match[2]}
    return None


def displayed_size(expected_bytes):
    # Both reviewed files are in the renderer's one-decimal MiB band.
    return f"{expected_bytes / 2**20:.1f} MiB"


def listed_size_matches(text, expected_bytes):
    rounded = displayed_size(expected_bytes)
    if text == rounded + " total listed file size":
        return True
    # The real comparison disambiguates equal rounded values with the full
    # byte count. Normalize only allowed grouping marks, never a suffix or
    # a different approximation. No RAM field is allowed on Browse-only rows.
    exact = re.fullmatch(
        re.escape(rounded) + r" \(([0-9]{1,3}(?:[, .][0-9]{3})+|[0-9]{1,12}) bytes\) total listed file size",
        text,
    )
    return bool(exact and int(re.sub(r"[, .]", "", exact[1])) == expected_bytes)


@contextmanager
def no_model_store(parent, require, receipt=None):
    """Pin the known private parent and witness even transient root creation."""
    root = parent / "models-v1"
    require(not os.path.lexists(root), "market-model-store-already-exists")
    before = parent.lstat()
    require(stat.S_ISDIR(before.st_mode) and before.st_uid == os.geteuid()
            and not before.st_mode & 0o077, "market-model-parent-not-private")
    libc = ctypes.CDLL(None, use_errno=True)
    init, add = libc.inotify_init1, libc.inotify_add_watch
    init.argtypes, init.restype = (ctypes.c_int,), ctypes.c_int
    add.argtypes, add.restype = (ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32), ctypes.c_int
    fd = init(os.O_NONBLOCK | os.O_CLOEXEC)
    require(fd >= 0, "market-model-store-watch-unavailable")
    try:
        watch = add(fd, os.fsencode(parent), MUTATION | LOST)
        require(watch >= 0, "market-model-store-watch-unavailable")
        require(not os.path.lexists(root), "market-model-store-changed")
        yield
    finally:
        try:
            current = parent.lstat()
            require((current.st_dev, current.st_ino) == (before.st_dev, before.st_ino),
                    "market-model-store-parent-changed")
            for _ in range(8):
                try:
                    packet = os.read(fd, 8192)
                except BlockingIOError:
                    break
                require(bool(packet), "market-model-store-watch-lost")
                offset = 0
                while offset < len(packet):
                    require(offset + EVENT.size <= len(packet), "market-model-store-watch-malformed")
                    watched, mask, _, count = EVENT.unpack_from(packet, offset)
                    offset += EVENT.size
                    require(offset + count <= len(packet), "market-model-store-watch-malformed")
                    name = packet[offset:offset + count].partition(b"\0")[0]
                    offset += count
                    require(watched == watch and not mask & LOST, "market-model-store-watch-lost")
                    require(name != b"models-v1", "market-model-store-written")
            else:
                require(False, "market-model-store-watch-bound")
            require(not os.path.lexists(root), "market-model-store-written")
            if receipt is not None:
                receipt["modelStoreUntouched"] = True
                receipt["managedModelPartFilesAbsent"] = True
        finally:
            os.close(fd)


def exact_query(window, field):
    entry = field.get_text_iface()
    return (entry is not None and entry.get_character_count() == len(QUERY)
            and window.atspi.Text.get_text(entry, 0, len(QUERY)) == QUERY)


def showing(window, node):
    return node is not None and node.get_state_set().contains(window.atspi.StateType.SHOWING)


def visible(window, node):
    if not showing(window, node):
        return False
    component = node.get_component_iface()
    position = window.geometry()
    if not position or component is None:
        return False
    box = component.get_extents(window.atspi.CoordType.SCREEN)
    left, top, width, height = position
    return (box.width > 0 and box.height > 0 and box.x < left + width and box.y < top + height
            and box.x + box.width > left and box.y + box.height > top)


def reveal(window, node, require, wait_for):
    window.assert_target()
    if not visible(window, node):
        component = require(node.get_component_iface(), "market-control-position-unavailable")
        component.scroll_to(window.atspi.ScrollType.ANYWHERE)
    window.assert_target()
    wait_for(lambda: visible(window, node), "market-control-not-in-owned-viewport", timeout=4)


def bounded_status(window, node):
    # The known two-sentence comparison copy can exceed the ordinary 180
    # character label projection. Never export the raw status or unrelated text.
    label = node.get_name() or ""
    if not label:
        text = node.get_text_iface()
        if text:
            length = text.get_character_count()
            if 0 < length <= 350:
                label = window.atspi.Text.get_text(text, 0, length) or ""
    return " ".join(label.split()) if 0 < len(label) <= 350 else ""


def row_texts(window, anchor, roles, require):
    """Read only the exact visible list item containing the attested control/text."""
    window.assert_target()
    row = anchor
    for _ in range(5):
        row = row.get_parent()
        if row is None or row.get_role() == roles.LIST_ITEM:
            break
    require(row is not None and row.get_role() == roles.LIST_ITEM, "market-variant-row-unverified")
    pending, texts = [row], set()
    for _ in range(30):
        if not pending:
            return texts
        node = pending.pop()
        if node is None:
            continue
        if visible(window, node):
            label = window.visible_text(node)
            if label:
                texts.add(label)
        count = node.get_child_count()
        require(0 <= count <= 12, "market-variant-row-unverified")
        pending.extend(node.get_child_at_index(index) for index in range(count))
    require(False, "market-variant-row-bound")


def private_model_parent(workspace, env, require):
    data = Path(env["XDG_DATA_HOME"])
    # host_launch installs a new private app-local data home below the
    # archive extraction, not the supervising account's XDG_DATA_HOME.
    require(data == workspace / "package/application/data", "market-private-xdg-scope")
    return private_parent(workspace, data / APP_ID, require)


def submit_search(window, search, field, heading, report, checkpoint, require, admit_search):
    """Re-attest after native scroll and as close to XTest input as possible."""
    roles, state = window.atspi.Role, window.atspi.StateType

    def recheck(clicked_bounds):
        def exact_inputs():
            window.assert_target()
            live_search = window.find_control("Find models", role_set(roles, "PUSH_BUTTON", "TOGGLE_BUTTON"))
            live_field = window.find_control("Search models", role_set(roles, "ENTRY", "TEXT"))
            live_heading = window.find_control("Model marketplace", (roles.HEADING,))
            require(live_search == search and live_field == field and live_heading == heading
                    and showing(window, live_heading) and showing(window, live_search)
                    and live_search.get_state_set().contains(state.ENABLED)
                    and live_search.get_state_set().contains(state.SENSITIVE)
                    and live_field.get_state_set().contains(state.FOCUSED)
                    and exact_query(window, live_field)
                    and not any(node.get_role() == roles.DIALOG and showing(window, node)
                                for node in window.owned_nodes()), "market-reviewed-query-no-longer-current")
            component = require(live_search.get_component_iface(), "market-control-position-unavailable")
            box = component.get_extents(window.atspi.CoordType.SCREEN)
            require((box.x, box.y, box.width, box.height) == clicked_bounds, "market-reviewed-search-position-changed")
            window.assert_target()

        admit_search(exact_inputs)
        checkpoint("market-live-search")
        report["metadataSearchAttempted"] = True

    window.click_node(search, recheck=recheck)
    report["metadataSearchSubmitted"] = True


def operate(window, workspace, env, report, checkpoint, require, wait_for, admit_search):
    roles = window.atspi.Role
    text = role_set(roles, "PARAGRAPH", "TEXT", "STATIC", "LABEL", "STATUS_BAR", "CODE")
    links = role_set(roles, "LINK")
    buttons = role_set(roles, "PUSH_BUTTON", "TOGGLE_BUTTON")
    parent = private_model_parent(workspace, env, require)

    def witness(label, allowed, reason):
        def probe():
            return window.find_control(label, allowed, predicate=lambda node:
                                       node.get_role() in allowed and showing(window, node)
                                       and window.visible_text(node) == label)
        control = wait_for(probe, reason, timeout=8)
        reveal(window, control, require, wait_for)
        return control

    def exact_result_or_blocked():
        window.assert_target()
        candidates = []
        for node in window.owned_nodes():
            role = node.get_role()
            if not showing(window, node):
                continue
            if role in text:
                require(bounded_status(window, node) != "Search unavailable.", "market-external-search-unavailable")
            if role not in buttons:
                continue
            label = window.visible_text(node)
            if label == REPO or label.startswith(REPO + " "):
                candidates.append(node)
        require(len(candidates) <= 1, "market-exact-listing-ambiguous")
        return candidates[0] if candidates else None

    def read_capacity():
        window.assert_target()
        candidates = [found for node in window.owned_nodes()
                      if node.get_role() in text and visible(window, node)
                      and (found := capacity_receipt(bounded_status(window, node)))]
        require(all(row == candidates[0] for row in candidates), "market-capacity-status-ambiguous")
        return candidates[0] if candidates else None

    report["contractVersion"] = CONTRACT_VERSION
    with no_model_store(parent, require, report):
        checkpoint("market-owned-navigation")
        witness("Model library", (roles.HEADING,), "market-local-model-route-not-visible")
        window.click("Browse marketplace", *links)
        heading = witness("Model marketplace", (roles.HEADING,), "market-owned-route-not-visible")
        witness("Search by model name or choose a publisher. Inspect a result to compare formats, download size, and access.",
                text, "market-initial-empty-search-not-visible")
        field = window.control("Search models", *role_set(roles, "ENTRY", "TEXT"))
        window.click_node(field)
        wait_for(lambda: field.get_state_set().contains(window.atspi.StateType.FOCUSED),
                 "market-search-not-focused", timeout=3)
        window.keys("ctrl+a")
        window.assert_target()
        require(field.get_state_set().contains(window.atspi.StateType.FOCUSED), "market-search-lost-focus")
        window.x("type", "--clearmodifiers", "--", QUERY)
        checkpoint("market-review-and-target")
        search = window.control("Find models", *buttons)
        submit_search(window, search, field, heading, report, checkpoint, require, admit_search)
        result = wait_for(exact_result_or_blocked, "market-exact-live-listing-not-visible", timeout=22)
        report["exactPublicListing"] = True
        checkpoint("market-inspect-reviewed-source")
        window.click_node(result)
        witness(REPO, (roles.HEADING,), "market-exact-repository-title-missing")
        window.click_node(window.disclosure("Publisher, license and pinned source", timeout=34))
        witness(REVISION, text, "market-reviewed-revision-not-visible")
        witness("apache-2.0", text, "market-reviewed-license-not-visible")
        report["pinnedRevision"] = REVISION
        report["observedLicense"] = "apache-2.0"

        for index, (filename, size, sha) in enumerate(VARIANTS):
            label = filename.removesuffix(".gguf")
            checkpoint(f"market-compare-variant-{index + 1}")
            window.click("Compare variants for this system", *buttons)
            expanded = witness("Close variant comparison", buttons, "market-comparison-not-open")
            reveal(window, expanded, require, wait_for)
            if index == 0:
                capacity = wait_for(read_capacity, "market-capacity-not-visible", timeout=8)
                capacity_filter = witness(FILTER_LABEL, role_set(roles, "CHECK_BOX"),
                                          "market-capacity-filter-not-visible")
                states = capacity_filter.get_state_set()
                state = window.atspi.StateType
                enabled = states.contains(state.ENABLED) and states.contains(state.SENSITIVE)
                require(enabled == (capacity["basis"] != "unavailable"), "market-capacity-filter-unverified")
                report["capacity"] = capacity
            choose = witness("Inspect " + label, buttons, "market-reviewed-compared-variant-not-visible")
            row = row_texts(window, choose, roles, require)
            require("Browse only" in row and any(listed_size_matches(item, size) for item in row),
                    "market-reviewed-browse-only-size-not-witnessed")
            window.click_node(choose)
            checkpoint(f"market-pin-{index + 1}")
            review = window.find_control("Review download", buttons)
            require(not showing(window, review), "market-unexpected-download-review")
            window.click_node(window.disclosure("Pinned file details (1)"))
            digest = witness("SHA-256: " + sha, text, "market-reviewed-sha256-not-visible")
            pinned_row = row_texts(window, digest, roles, require)
            require(filename in pinned_row and displayed_size(size) in pinned_row,
                    "market-reviewed-filename-or-size-not-witnessed")
            report.setdefault("pinnedBrowseOnlyVariants", []).append(
                {"filename": filename, "sha256": sha, "displayedSize": displayed_size(size)},
            )

        checkpoint("market-library-stayed-empty")
        window.click("Open model library", *links)
        expect_empty(window, text, buttons, "market-library", checkpoint, wait_for)
        for node in window.owned_nodes():
            if showing(window, node):
                require(node.get_role() != roles.DIALOG, "market-unexpected-modal")
    report.update(stage="market-ui-evidence-complete",
                  testRequestedReviewOrPayload=False, testRequestedRuntime=False)
