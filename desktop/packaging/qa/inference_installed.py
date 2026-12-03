"""Read-only installed inference smoke over the ordinary package's XTest/AT-SPI."""
import os
from pathlib import Path

from models_installed import APP_ID, role_set

DESTINATIONS = {
    "services": ("Inference services", "Start or stop an owned local model server"),
    "playground": ("Playground", "Try prompts on your ready local service"),
    "tuning": ("Benchmark & Tune", "Measure an isolated worker and review its settings"),
}
MISSING_RUNTIME = ("The pinned Rusty Llama component is not installed in the default managed location. "
                   "Install Rusty Llama from Components.")
NO_BASELINE = ("Start a managed Rusty Llama service with an installed model and an explicit context size. "
               "After it is ready, stop it to establish a baseline.")
FLATPAK_OFFLINE = ("This Flatpak does not start inference services here or on the Linux host. "
                   "You can still verify models in its private library.")
PROBE_TEXT = "rusty-local-smoke"
NO_VERIFIED_RUNTIME = "No verified runtimes were found on this target."


def selected_source(requested, package_source):
    """A bare flag or a stale approval must not qualify a different package."""
    return requested is not None and requested == package_source


def paths_without_runtime_or_models(workspace, stage, mode, env, require):
    workspace = Path(workspace).resolve(strict=True)
    home = Path(stage) / "home"
    if mode == "appimage":
        require(env and Path(env.get("HOME", "/")) == home, "inference-appimage-private-home")
        data = Path(env["XDG_DATA_HOME"])
    else:
        data = home / ".var/app" / APP_ID / "data"
    paths = (home / ".mlstack/components/llama-cpp", data / APP_ID / "models-v1")
    require(all(path.is_relative_to(workspace) and path.resolve().is_relative_to(workspace)
                for path in paths), "inference-private-state-scope")
    require(not any(os.path.lexists(path) for path in paths), "inference-unexpected-local-assets")
    return paths


def expect_inventory_missing(window, phase, wait_for):
    status = role_set(window.atspi.Role, "STATUS_BAR")
    expected = {"settled": (NO_VERIFIED_RUNTIME, status, True)}
    receipt = window.evidence.setdefault("inferenceInventoryStatus", {})[phase] = {}

    def settled():
        fact = window.fixed_text_witnesses(expected)["settled"]
        receipt.update(fact)
        return fact["showing"] and fact["inViewport"]

    wait_for(settled, "inference-inventory-not-stable", timeout=12)


def operate(window, workspace, stage, mode, env, checkpoint, require, wait_for):
    roles, state = window.atspi.Role, window.atspi.StateType
    text = role_set(roles, "PARAGRAPH", "TEXT", "STATIC", "LABEL", "STATUS_BAR")
    link = role_set(roles, "LINK")
    button = role_set(roles, "PUSH_BUTTON", "TOGGLE_BUTTON")
    heading = role_set(roles, "HEADING")
    entry = role_set(roles, "ENTRY", "TEXT")
    target = "This native Linux app" if mode == "appimage" else "This Flatpak app"

    def showing(label, kinds):
        node = window.find_control(label, kinds)
        return node if node and node.get_state_set().contains(state.SHOWING) else None

    def visible(label, kinds, code):
        return wait_for(lambda: showing(label, kinds), code, timeout=12)

    def hidden(label, kinds, code):
        require(showing(label, kinds) is None, code)

    def focus_node(node):
        window.assert_target()
        component = require(node.get_component_iface(), "inference-control-no-component")
        component.scroll_to(window.atspi.ScrollType.ANYWHERE)
        window.assert_target()
        require(component.grab_focus(), "inference-control-focus-refused")
        return wait_for(lambda: node.get_state_set().contains(state.FOCUSED) and node,
                        "inference-control-not-focused", timeout=3)

    def focus(label, kinds):
        return focus_node(visible(label, kinds, "inference-navigation-control-missing"))

    def menu_route(route):
        title, description = DESTINATIONS[route]

        def link_name():
            # WebKit may name a link by its visible heading alone or by both
            # children. Neither first-match nor an unintended route may pass.
            matches = [name for name in (title, title + " " + description) if showing(name, link)]
            require(len(matches) <= 1, "inference-menu-destination-ambiguous")
            return matches[0] if matches else None

        require(not link_name(), "inference-menu-not-collapsed")
        focus_node(window.disclosure("Inference"))
        window.keys("Return")
        label = wait_for(link_name, "inference-menu-destination-not-open", timeout=8)
        focus(label, link)
        window.keys("Return")
        visible(title, heading, "inference-route-heading-missing")
        wait_for(lambda: not link_name(), "inference-menu-did-not-close", timeout=5)

    def services(phase):
        visible(target, heading, "inference-service-target-missing")
        visible("No service running", heading, "inference-service-state-not-empty")
        if mode == "appimage":
            visible("Runtime inventory", heading, "inference-native-inventory-missing")
            visible(MISSING_RUNTIME, text, "inference-pinned-local-runtime-proof-missing")
            expect_inventory_missing(window, phase, wait_for)
            review = visible("Review service launch", button, "inference-service-review-control-missing")
            disabled(review, "inference-unverified-service-review-enabled")
        else:
            visible(FLATPAK_OFFLINE, text, "inference-flatpak-scope-missing")
            visible("Your model library", heading, "inference-flatpak-model-library-link-group-missing")
            hidden("Runtime inventory", heading, "inference-flatpak-host-inventory-exposed")
            hidden("Review service launch", button, "inference-flatpak-service-review-exposed")
        hidden("Open Playground", link, "inference-unready-service-exposed-playground")

    def disabled(node, code):
        states = node.get_state_set()
        require(not states.contains(state.ENABLED) and not states.contains(state.SENSITIVE), code)

    checkpoint("inference-empty-private-state")
    paths = paths_without_runtime_or_models(workspace, stage, mode, env, require)
    checkpoint("inference-services-native-keyboard")
    menu_route("services")
    services("first")

    checkpoint("inference-playground-no-ready-service")
    menu_route("playground")
    visible(target, heading, "inference-playground-target-missing")
    visible(FLATPAK_OFFLINE if mode == "flatpak" else
            "No managed local service is ready. Start one from Inference services.",
            text, "inference-playground-no-service-proof-missing")
    visible("Start a ready local service to send a prompt.", text, "inference-playground-gate-copy-missing")
    prompt = focus("Prompt", entry)
    body = require(prompt.get_text_iface(), "inference-prompt-value-interface-missing")
    require(not prompt.get_state_set().contains(state.EDITABLE) and body.get_character_count() == 0,
            "inference-unready-prompt-is-editable")
    window.assert_target()
    window.x("type", "--clearmodifiers", "--", PROBE_TEXT)
    require(body.get_character_count() == 0, "inference-unready-prompt-accepted-text")
    send = visible("Send prompt", button, "inference-unready-send-control-missing")
    disabled(send, "inference-unready-send-enabled")
    window.click("Send prompt", *button)
    require(body.get_character_count() == 0, "inference-unready-prompt-changed-after-send")
    visible("No messages yet. Try a short question to check your local setup.", text,
            "inference-unready-send-changed-conversation")
    hidden("Cancel response", button, "inference-unready-send-started")

    checkpoint("inference-tuning-no-eligible-worker")
    menu_route("tuning")
    if mode == "appimage":
        visible("No eligible local benchmark", heading, "inference-tuning-empty-state-missing")
        visible(NO_BASELINE, text, "inference-tuning-native-baseline-proof-missing")
        visible("Refresh eligible models", button, "inference-tuning-recovery-action-missing")
    else:
        visible(target, heading, "inference-tuning-target-missing")
        visible(FLATPAK_OFFLINE, text, "inference-flatpak-tuning-scope-missing")
        hidden("Refresh eligible models", button, "inference-flatpak-worker-refresh-exposed")
    for label in ("Review benchmark", "Start reviewed benchmark", "Review this measured profile", "Apply for future launch"):
        hidden(label, button, "inference-unqualified-benchmark-or-profile-exposed")
    hidden("Benchmark results", heading, "inference-unqualified-benchmark-produced-results")
    hidden("Benchmark in progress", heading, "inference-unqualified-benchmark-started")

    checkpoint("inference-services-native-reopen")
    menu_route("services")
    services("reopened")
    require(not any(os.path.lexists(path) for path in paths), "inference-read-only-route-created-assets")
    require(not (stage / "unexpected-invocation.json").exists(), "inference-routes-invoked-companion")
    return {"schema": 1, "status": "verified", "nativeMenuRoutes": ["services", "playground", "tuning", "services"],
            "runtime": "pinned-owner-artifact-not-installed" if mode == "appimage" else "offline-flatpak-no-managed-runtime",
            "unreadyPromptReadOnly": True, "nativeSendAttemptInert": True, "tuningReviewUnavailable": True,
            "modelOrRuntimeAssetsCreated": False, "networkCapableActionTaken": False,
            "networkPolicy": "installed-flatpak-restricted" if mode == "flatpak" else "appimage-packet-egress-not-measured",
            "liveInferenceTested": False, "gpuTested": False}
