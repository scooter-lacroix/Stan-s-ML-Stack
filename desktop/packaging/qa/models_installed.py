"""Installed-package model smoke using existing owned X11/AT-SPI controls.

No renderer injection, model stub, download, installation, or trust change.
A plain file in the expected private store location briefly exercises the
genuine native read error, then is removed and the user-visible retry tested.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import stat

APP_ID = "io.github.scooterlacroix.RustyStack"
ERROR = "The local model library could not be read."
LOADING = "Checking your local model library…"
EMPTY = "No managed model files are recorded here. Start by finding a model in the marketplace."
ZERO = "Page 1 · 0 models shown · 0 B in listed files"
OFFLINE = ("This Flatpak is offline by design. You can verify files already in its private library; "
           "use the native Linux package for online discovery.")
OFFLINE_REPLY = ("This offline Flatpak does not connect to Hugging Face. Use the native Linux "
                 "package for online discovery and downloads.")


def private_parent(workspace, parent, require):
    """Never touch the real home, any symlink, or a nonprivate fixture."""
    workspace, parent = Path(workspace), Path(parent)
    require(workspace.is_absolute() and not workspace.is_symlink()
            and workspace.resolve(strict=True) == workspace
            and parent.is_relative_to(workspace) and parent != workspace, "model-private-scope")
    for component in reversed(list(parent.relative_to(workspace).parents)):
        directory = workspace / component
        info = directory.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o022, "model-private-scope-parent")
    # Applicable test path is app-local data inside a fresh private session.
    # Flatpak creates its own data root; only the final app-id folder may be absent.
    try:
        parent.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o022, "model-private-scope-parent")
    return parent


@contextmanager
def blocked_store(path, require):
    """Reject existing files and never unlink a replacement fixture."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        owned = os.fstat(fd)
        os.write(fd, b"Rusty Stack QA: expected local model store is temporarily blocked.\n")
        yield
    finally:
        try:
            current = path.lstat()
        finally:
            os.close(fd)
        require(stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino, current.st_nlink)
                == (owned.st_dev, owned.st_ino, 1), "model-qa-marker-identity")
        path.unlink()


def role_set(roles, *names):
    return tuple(role for name in names if (role := getattr(roles, name, None)) is not None)


def expect_empty(window, text, buttons, prefix, checkpoint, wait_for):
    expected = {
        "empty": (EMPTY, text, False),
        "zero": (ZERO, text, True),
        "readError": (ERROR, text, False),
        "loading": (LOADING, text, False),
        "retry": ("Retry local library", buttons, False),
    }
    witness = window.evidence["modelEmptyView"] = {"phase": prefix, "loadingObserved": False}

    def settled(*keys):
        facts = window.fixed_text_witnesses(expected)
        witness["current"] = facts
        witness["loadingObserved"] |= facts["loading"]["showing"]
        # A stale prior summary beside an error or loading indicator is not
        # recovery. Require the exact final copy inside this owned viewport.
        return (not any(facts[key]["showing"] for key in ("readError", "loading", "retry"))
                and all(facts[key]["showing"] and facts[key]["inViewport"] for key in keys))

    checkpoint(prefix + "-empty-copy")
    wait_for(lambda: settled("empty"), "model-empty-state-not-visible", timeout=12)
    checkpoint(prefix + "-zero-summary")
    wait_for(lambda: settled("empty", "zero"), "model-zero-summary-not-visible", timeout=12)


def operate(window, workspace, stage, mode, env, checkpoint, require, wait_for):
    roles = window.atspi.Role
    text = role_set(roles, "PARAGRAPH", "TEXT", "STATIC", "LABEL", "STATUS_BAR")
    links = role_set(roles, "LINK")
    buttons = role_set(roles, "PUSH_BUTTON", "TOGGLE_BUTTON", "DISCLOSURE_TRIANGLE")

    def menu_link():
        names = ("Model library Manage your local model files", "Model library")
        matched = [node for name in names if (node := window.find_control(name, links))
                   and node.get_state_set().contains(window.atspi.StateType.SHOWING)]
        require(len(matched) <= 1, "model-library-destination-ambiguous")
        return matched[0] if matched else None

    def visible_label(label, *where):
        def probe():
            node = window.find_control(label, where)
            return node and node.get_state_set().contains(window.atspi.StateType.SHOWING)
        wait_for(probe, "model-expected-visible-evidence", timeout=12)

    checkpoint("models-private-storage")
    if mode == "appimage":
        parent = Path(env["XDG_DATA_HOME"]) / APP_ID
        storage_scope = "private-native-linux-xdg-data"
    else:
        parent = stage / "home" / ".var/app" / APP_ID / "data" / APP_ID
        storage_scope = "private-flatpak-app-xdg-data"
    parent = private_parent(workspace, parent, require)
    model_root = parent / "models-v1"
    with blocked_store(model_root, require):
        checkpoint("models-open-installed-menu")
        require(menu_link() is None, "model-library-menu-not-collapsed")
        window.click_node(window.disclosure("Inference"))
        link = wait_for(menu_link, "model-library-destination-not-visible", timeout=8)
        window.click_node(link)
        visible_label("Model library", roles.HEADING)
        visible_label("Installed models", roles.HEADING)
        visible_label(ERROR, *text)

    checkpoint("models-real-local-retry")
    window.click("Retry local library", *buttons)
    expect_empty(window, text, buttons, "models-retry", checkpoint, wait_for)
    require(not os.path.lexists(model_root), "model-list-must-not-create-storage")
    checkpoint("models-marketplace-navigation")
    window.click("Browse marketplace", *links)
    visible_label("Model marketplace", roles.HEADING)
    result = "form-present-no-search-submitted"
    if mode == "flatpak":
        visible_label(OFFLINE, *text)
        search = window.control("Find models", *buttons)
        state = search.get_state_set()
        availability = window.atspi.StateType
        if any(state.contains(flag) for flag in (availability.ENABLED, availability.SENSITIVE, availability.FOCUSABLE)):
            field = window.control("Search models", *role_set(roles, "ENTRY", "TEXT"))
            window.assert_target()
            component = require(field.get_component_iface(), "models-offline-search-component")
            require(component.grab_focus(), "models-offline-search-grab-focus")
            wait_for(lambda: field.get_state_set().contains(availability.FOCUSED),
                     "models-offline-search-focus", timeout=3)
            window.assert_target()
            window.x("type", "--clearmodifiers", "--", "rusty-stack-qa-offline")
            window.click("Find models", *buttons)
            visible_label(OFFLINE_REPLY, *text)
            result = "offline-banner-and-native-rejection"
        else:
            result = "offline-banner-and-disabled-search"
    else:
        window.control("Find models", *buttons)
    window.click("Open model library", *links)
    expect_empty(window, text, buttons, "models-library-return", checkpoint, wait_for)
    return {"schema": 1, "status": "verified", "menu": "owned-native-input", "storageScope": storage_scope,
            "expectedStoreReadRefused": True, "recoveredEmptyCount": 0, "storeCreatedOnRead": False,
            "marketplace": result, "modelDownload": False, "selectedWslTested": False,
            "inference": False}
