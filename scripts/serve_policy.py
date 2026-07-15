#  uv run scripts/serve_policy.py --env ALOHA --default_prompt='clean the table' --print-obs-full

import dataclasses
import enum
import logging
import os
import pprint
import socket
import sys
from typing import Any

import numpy as np
import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    # Print observations received from the websocket client before running inference.
    print_obs: bool = False
    # Print full observation values. By default, large arrays are summarized.
    print_obs_full: bool = False
    # Display camera observations in an OpenCV window before running inference.
    visualize_cameras: bool = False
    # Optional camera keys to display. Leave empty to display all detected camera images.
    visualize_camera_keys: tuple[str, ...] = ()
    # Height of each displayed camera tile. Set <= 0 to keep the original image height.
    visualize_camera_tile_height: int = 240

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="/home/shu/checkpoints/pi05/pi05_clean_table_complex/49999",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


class PrintObsPolicy(_policy.BasePolicy):
    def __init__(self, policy: _policy.BasePolicy, *, full: bool = False) -> None:
        self._policy = policy
        self._full = full
        self._step = 0

    def infer(self, obs: dict) -> dict:  # type: ignore[override]
        self._step += 1
        if self._full:
            logging.info("Client obs step %d:\n%s", self._step, pprint.pformat(obs, width=120))
        else:
            logging.info("Client obs step %d:\n%s", self._step, pprint.pformat(_summarize_obs(obs), width=120))
        return self._policy.infer(obs)

    def reset(self) -> None:
        self._policy.reset()


class CameraVisualizationPolicy(_policy.BasePolicy):
    def __init__(
        self,
        policy: _policy.BasePolicy,
        *,
        camera_keys: tuple[str, ...] = (),
        tile_height: int = 240,
        window_name: str = "openpi camera observations",
    ) -> None:
        self._policy = policy
        self._camera_keys = _normalize_camera_key_filter(camera_keys)
        self._tile_height = tile_height
        self._window_name = window_name
        self._cv2: Any | None = None
        self._enabled = True
        self._warned_no_images = False
        self._step = 0

    def infer(self, obs: dict) -> dict:  # type: ignore[override]
        self._step += 1
        self._visualize(obs)
        return self._policy.infer(obs)

    def reset(self) -> None:
        self._policy.reset()

    def _visualize(self, obs: dict) -> None:
        if not self._enabled:
            return

        frames = _extract_camera_images(obs, self._camera_keys)
        if not frames:
            if not self._warned_no_images:
                logging.warning("Camera visualization enabled, but no image-like observations were found.")
                self._warned_no_images = True
            return

        cv2 = self._load_cv2()
        if cv2 is None:
            return

        try:
            canvas = _make_camera_canvas(frames, cv2=cv2, tile_height=self._tile_height, step=self._step)
            cv2.imshow(self._window_name, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
        except Exception as exc:
            logging.warning("Camera visualization failed; disabling it: %s", exc)
            self._enabled = False
            return

        if key in (27, ord("q")):
            cv2.destroyWindow(self._window_name)
            self._enabled = False
            logging.info("Camera visualization disabled from OpenCV window.")

    def _load_cv2(self) -> Any | None:
        if self._cv2 is not None:
            return self._cv2

        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            logging.warning(
                "Camera visualization requested, but no DISPLAY/WAYLAND_DISPLAY is available; disabling it."
            )
            self._enabled = False
            return None

        try:
            import cv2
        except ImportError:
            logging.warning("Camera visualization requested, but opencv-python is not installed; disabling it.")
            self._enabled = False
            return None

        self._cv2 = cv2
        try:
            cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        except Exception as exc:
            logging.warning("Could not create camera visualization window; disabling it: %s", exc)
            self._enabled = False
            return None
        return cv2


def _normalize_camera_key_filter(camera_keys: tuple[str, ...]) -> set[str]:
    normalized = set()
    for key_group in camera_keys:
        for raw_key in key_group.split(","):
            key = raw_key.strip()
            if key:
                normalized.add(key)
    return normalized


def _extract_camera_images(obs: dict, camera_keys: set[str]) -> list[tuple[str, np.ndarray]]:
    frames: list[tuple[str, np.ndarray]] = []
    seen: set[str] = set()

    def add_image(source_key: str, label: str, image: Any, mask: Any = None) -> None:
        if source_key in seen or not _camera_key_matches(source_key, label, camera_keys):
            return
        if mask is not None and not _mask_is_true(mask):
            return
        display_image = _to_display_image(image)
        if display_image is None:
            return
        seen.add(source_key)
        frames.append((label, display_image))

    def add_image_dict(source_key: str, images: Any, masks: Any = None) -> None:
        if not isinstance(images, dict):
            if images is not None:
                add_image(source_key, source_key.rsplit("/", maxsplit=1)[-1], images)
            return

        for name, image in images.items():
            mask = masks.get(name) if isinstance(masks, dict) else None
            add_image(f"{source_key}/{name}", str(name), image, mask)

    add_image_dict("images", obs.get("images"))
    add_image_dict("image", obs.get("image"), obs.get("image_mask"))
    add_image_dict("observation/images", obs.get("observation/images"))
    add_image_dict("observation/image", obs.get("observation/image"), obs.get("observation/image_mask"))

    observation = obs.get("observation")
    if isinstance(observation, dict):
        add_image_dict("observation/images", observation.get("images"))
        add_image_dict("observation/image", observation.get("image"), observation.get("image_mask"))
        for key, value in observation.items():
            if _is_image_key(str(key)):
                add_image_dict(f"observation/{key}", value)

    for raw_key, value in obs.items():
        key = str(raw_key)
        if _is_image_key(key):
            add_image_dict(key, value)

    return frames


def _camera_key_matches(source_key: str, label: str, camera_keys: set[str]) -> bool:
    if not camera_keys:
        return True
    return source_key in camera_keys or label in camera_keys or source_key.rsplit("/", maxsplit=1)[-1] in camera_keys


def _is_image_key(key: str) -> bool:
    key = key.lower()
    return "image" in key or "camera" in key or "rgb" in key or "cam_" in key


def _mask_is_true(mask: Any) -> bool:
    try:
        mask_array = np.asarray(mask)
    except Exception:
        return bool(mask)
    if mask_array.size == 0:
        return False
    return bool(mask_array.reshape(-1)[0])


def _to_display_image(value: Any) -> np.ndarray | None:
    try:
        image = np.asarray(value)
    except Exception:
        return None

    if image.size == 0 or not np.issubdtype(image.dtype, np.number):
        return None

    while image.ndim > 3:
        if image.shape[0] == 0:
            return None
        image = image[0]

    if image.ndim == 2:
        image = image[..., None]
    elif image.ndim == 3:
        channels_first = image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4)
        if channels_first:
            image = np.moveaxis(image, 0, -1)
    else:
        return None

    if image.ndim != 3 or image.shape[0] < 2 or image.shape[1] < 2:
        return None

    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    elif image.shape[-1] != 3:
        return None

    if np.issubdtype(image.dtype, np.floating):
        image = np.nan_to_num(image.astype(np.float32, copy=False), nan=0.0, posinf=255.0, neginf=0.0)
        min_value = float(np.min(image))
        max_value = float(np.max(image))
        if min_value >= -1.0 and max_value <= 1.0:
            image = (image + 1.0) * 127.5 if min_value < 0.0 else image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    else:
        image = np.clip(image, 0, 255).astype(np.uint8, copy=False)

    return np.ascontiguousarray(image)


def _make_camera_canvas(
    frames: list[tuple[str, np.ndarray]],
    *,
    cv2: Any,
    tile_height: int,
    step: int,
) -> np.ndarray:
    label_height = 28
    gap = 4
    tiles = [
        _make_camera_tile(label, image, cv2=cv2, tile_height=tile_height, label_height=label_height)
        for label, image in frames
    ]

    height = max(tile.shape[0] for tile in tiles)
    width = sum(tile.shape[1] for tile in tiles) + gap * (len(tiles) - 1)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)

    x_offset = 0
    for tile in tiles:
        canvas[: tile.shape[0], x_offset : x_offset + tile.shape[1]] = tile
        x_offset += tile.shape[1] + gap

    cv2.putText(
        canvas,
        f"step {step}",
        (8, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _make_camera_tile(
    label: str,
    image: np.ndarray,
    *,
    cv2: Any,
    tile_height: int,
    label_height: int,
) -> np.ndarray:
    if tile_height > 0 and image.shape[0] != tile_height:
        scale = tile_height / image.shape[0]
        tile_width = max(1, round(image.shape[1] * scale))
        image = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)

    tile = np.full((image.shape[0] + label_height, image.shape[1], 3), 16, dtype=np.uint8)
    tile[label_height:] = image
    cv2.putText(
        tile,
        label[:60],
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return tile


def _summarize_obs(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _summarize_obs(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_summarize_obs(item) for item in value)
    if isinstance(value, np.ndarray):
        summary: dict[str, Any] = {
            "type": "ndarray",
            "shape": value.shape,
            "dtype": str(value.dtype),
        }
        if value.size and np.issubdtype(value.dtype, np.number):
            summary["min"] = float(np.min(value))
            summary["max"] = float(np.max(value))
            summary["mean"] = float(np.mean(value))
        return summary
    return value


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")
    if args.print_obs or args.print_obs_full:
        policy = PrintObsPolicy(policy, full=args.print_obs_full)
    if args.visualize_cameras:
        policy = CameraVisualizationPolicy(
            policy,
            camera_keys=args.visualize_camera_keys,
            tile_height=args.visualize_camera_tile_height,
        )

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
