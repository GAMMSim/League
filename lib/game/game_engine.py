from typing import Any, Dict, List, Optional, Tuple, Set, Union
from contextlib import nullcontext
from typeguard import typechecked, suppress_type_checks
import networkx as nx
import traceback
import importlib
import os
import time

try:
    from lib.core.console import *
    from lib.core.apsp_cache import get_apsp_length_cache, get_cached_distance
    from lib.game.agent_engine import AgentEngine
    from lib.game.sensor_engine import SensorEngine
    from lib.game.interaction_engine import InteractionEngine
    from lib.game.visualization_engine_new import VisEngine
    from lib.core.logger import Logger
    from lib.sensor.base_sensor import set_clock as set_carrier_clock
except ImportError:
    from ..core.console import *
    from ..core.apsp_cache import get_apsp_length_cache, get_cached_distance
    from ..game.agent_engine import AgentEngine
    from ..game.sensor_engine import SensorEngine
    from ..game.interaction_engine import InteractionEngine
    from .visualization_engine_new import VisEngine
    from ..core.logger import Logger
    from ..sensor.base_sensor import set_clock as set_carrier_clock

# Development-only helper (lib/utils/dropbox.py), not part of the public release.
try:
    from lib.utils.dropbox import ignore_policy_cache
except ImportError:
    try:
        from ..utils.dropbox import ignore_policy_cache
    except ImportError:
        def ignore_policy_cache() -> None:
            """No-op where the helper is absent."""


@typechecked
class GameEngine:
    """
    Main game engine that coordinates the entire game loop.
    Handles movement validation, strategy execution, interactions, payoffs, and termination.
    """

    def __init__(
        self,
        ctx: Any,
        graph: nx.Graph,
        config: Dict[str, Any],
        agent_engine: AgentEngine,
        interaction_engine: InteractionEngine,
        vis_engine: Optional[VisEngine] = None,
        logger: Optional[Logger] = None,
    ):
        self.ctx = ctx
        self.graph = graph
        self.config = config
        self.agent_engine = agent_engine
        self.interaction_engine = interaction_engine
        self.vis_engine = vis_engine
        self.logger = logger

        # Game state
        self.time_counter = 0
        self.is_running = False
        self.game_terminated = False

        # Enable the once-per-tick memo for shared static carrier sensors: a
        # sensor sense()'d again within the same tick reuses its cached result.
        set_carrier_clock(lambda: self.time_counter)

        # Game configuration
        self.game_config = config.get("game", {})
        self.max_time = self.game_config.get("max_time", 1000)

        # Filtered config view for strategies — references only, built once at init.
        # Exposed to strategies via state["rule_config"] each turn.
        _agents_cfg = config.get("agents", {})
        self._rule_config = {
            "red_global":  _agents_cfg.get("red_global", {}),
            "blue_global": _agents_cfg.get("blue_global", {}),
            "environment": config.get("environment", {}),
        }

        # Payoff tracking
        self.red_payoff_accum = 0.0
        self.blue_payoff_accum = 0.0
        self.red_captures = 0
        self.blue_captures = 0
        self.red_killed = 0
        self.blue_killed = 0
        self.discovered_flags: Set[int] = set()
        self.discovered_flags_count = 0
        # Share the discovered_flags set with the interaction engine so it can
        # enforce discovery-before-capture (flags must be sensed before captured).
        self.interaction_engine._discovered_flags = self.discovered_flags

        # Payoff breakdown (for HUD)
        self.red_tag_penalty = 0.0
        self.red_capture_reward = 0.0
        self.red_discover_reward = 0.0
        self.step_payoff_breakdown = self._empty_step_payoff_breakdown()

        # Flag positions from config
        self.flag_config = self.config.get("flags", {})

        # Strategy storage
        self.strategies: Dict[str, Any] = {}
        self._agent_death_time: Dict[str, int] = {}
        self._first_tag_time: Optional[int] = None
        self._first_capture_time: Optional[int] = None
        self._first_discover_time: Optional[int] = None

        # Strategy wall-clock timing (accumulated per game)
        self._red_strategy_time: float = 0.0
        self._blue_strategy_time: float = 0.0
        self._red_strategy_calls: int = 0
        self._blue_strategy_calls: int = 0
        self._red_strategy_errors: int = 0
        self._blue_strategy_errors: int = 0

    def _empty_step_payoff_breakdown(self) -> Dict[str, Dict[str, float]]:
        return {
            "red": {"capture": 0.0, "tag": 0.0, "discover": 0.0, "total": 0.0},
            "blue": {"capture": 0.0, "tag": 0.0, "discover": 0.0, "total": 0.0},
        }

    # ---------- Convenience / Builder APIs (new) ----------

    @classmethod
    def from_runtime(
        cls,
        ctx: Any,
        graph: nx.Graph,
        config: Dict[str, Any],
        agent_engine: AgentEngine,
        interaction_engine: InteractionEngine,
        vis_engine: Optional[VisEngine],
        logger: Optional[Logger],
    ) -> "GameEngine":
        """Construct directly from prebuilt subsystems."""
        return cls(ctx, graph, config, agent_engine, interaction_engine, vis_engine, logger)

    @staticmethod
    def load_strategies(
        red_strategy: Union[str, Any, None],
        blue_strategy: Union[str, Any, None],
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """
        Accept module objects or import strings. Returns (red_module, blue_module).
        """

        def _ensure_module(maybe_mod: Union[str, Any, None]) -> Optional[Any]:
            if maybe_mod is None:
                return None
            if isinstance(maybe_mod, str):
                return importlib.import_module(maybe_mod)
            return maybe_mod

        modules = _ensure_module(red_strategy), _ensure_module(blue_strategy)
        ignore_policy_cache()  # a policy may create policy_files/ on import
        return modules

    @staticmethod
    def build_runtime(
        config: Dict[str, Any],
        graph: Optional[nx.Graph] = None,
        *,
        ctx: Optional[Any] = None,
        root_path: Optional[str] = None,
        log_name: Optional[str] = "result",
        log_dir: Optional[str] = None,
        vis_engine_kind: Optional[Any] = None,
        record: bool = False,
        vis: bool = True,
    ) -> Tuple[Any, nx.Graph, VisEngine, SensorEngine, AgentEngine, InteractionEngine, Optional[Logger]]:
        """
        Build the full runtime (ctx, graph, vis, sensors, agents, interaction, logger).
        If ctx/graph are missing, create them from config using repo utilities.
        If log_name is None, no logger will be created and no logging will occur.
        Recording is independent of logging.
        """
        # Lazy imports to avoid module import cycles when this file is library-imported
        from lib.config.config_loader import ConfigLoader  # not used here but kept to mirror original imports
        from lib.utils.file_utils import export_graph_config, get_directories
        from lib.core.logger import Logger as _Logger
        from lib.game.sensor_engine import SensorEngine
        from lib.core.visibility_lookup import sync_ranges_to_models

        # The visibility model owns each sensor's range; bring the older
        # per-team/per-tower radius settings in line with it before anything
        # (agents, visuals, flag discovery) reads them.
        for message in sync_ranges_to_models(config):
            warning(message)

        # 1) Context & graph
        if ctx is None:
            import gamms  # local import to avoid hard dependency at import-time

            vis_cfg = config.get("visualization", {}) or {}
            w, h = vis_cfg.get("window_size", [1200, 800]), vis_cfg.get("window_size", [1200, 800])
            vis_kwargs = {
                "width": w[0] if isinstance(w, list) and len(w) > 0 else 1200,
                "height": w[1] if isinstance(w, list) and len(w) > 1 else 800,
            }
            if vis:
                engine_kind = vis_engine_kind or getattr(gamms.visual.Engine, "PYGAME", None)
            else:
                engine_kind = getattr(gamms.visual.Engine, "NO_VIS", None)
            # graph_engine=MEMORY avoids gamms's SQLITE GraphEngine, which creates
            # a tempfile.TemporaryDirectory(dir=".") per context -- littering the
            # repo root with leaked tmp<hash>/ dirs whenever a run doesn't exit
            # cleanly (killed background job, crash). MEMORY skips the tempdir
            # entirely; verified byte-identical game outcomes against SQLITE.
            ctx = gamms.create_context(
                vis_engine=engine_kind,
                vis_kwargs=vis_kwargs,
                graph_engine=gamms.graph.Engine.MEMORY,
            )
            
        # Create logger only if log_name is provided; write to log_dir if given
        logger = _Logger(log_name, path=log_dir or "") if log_name is not None else None
        
        # Recording is independent of logging
        if record:
            # Generate a recording filename with timestamp
            timestamp = int(time.time())
            recording_filename = f"recording_{timestamp}.ggr"
            ctx.record.start(path=recording_filename.replace(".ggr", ""))
            success(f"Recording enabled: {recording_filename}")

        if graph is None:
            import pathlib

            current_path = pathlib.Path(__file__).resolve()
            root = current_path.parent.parent.parent if root_path is None else pathlib.Path(root_path)
            dirs = get_directories(str(root))
            graph = export_graph_config(config, dirs)
        # Pre-warm shared APSP cache once for simulator internals.
        try:
            get_apsp_length_cache(graph)
        except Exception as e:
            warning(f"Failed to prebuild APSP distance cache: {e}")
        # Attach the graph to ctx if available
        try:
            ctx.graph.attach_networkx_graph(graph)  # type: ignore[attr-defined]
        except Exception:
            pass  # Some contexts may not expose this; safe to ignore

        # 2) Visualization
        vis_engine = VisEngine(ctx, config, graph=graph, vis=vis)

        # 3) Sensors
        sensor_engine = SensorEngine(ctx, config, graph)

        # 4) Agents
        agent_engine = AgentEngine(ctx, ["red", "blue"], vis_engine=vis_engine, sensor_engine=sensor_engine)
        agent_engine.create_agents_from_config(config)

        # 5) Interactions
        interaction_engine = InteractionEngine(agent_engine, graph, config)

        return ctx, graph, vis_engine, sensor_engine, agent_engine, interaction_engine, logger

    @staticmethod
    def _video_name_from_json(json_filename: str) -> str:
        stem = os.path.splitext(os.path.basename(json_filename))[0]
        parts = stem.rsplit("_", 2)
        if len(parts) == 3:
            prefix, hash_part, timestamp = parts
            is_hex_hash = len(hash_part) == 16 and all(ch in "0123456789abcdefABCDEF" for ch in hash_part)
            if is_hex_hash and timestamp.isdigit():
                return f"{prefix}_{timestamp}.mp4"
        return f"{stem}.mp4"

    @staticmethod
    def _warn_unsupported_python() -> None:
        import sys as _sys
        _major, _minor = _sys.version_info[:2]
        if (_major, _minor) < (3, 11):
            warning(f"Python {_major}.{_minor} is too old. Python 3.11 or 3.12 is recommended.")
        elif (_major, _minor) > (3, 12):
            warning(f"Python {_major}.{_minor} is newer than recommended. Use Python 3.11 or 3.12 to avoid compatibility issues with gamms.")

    @staticmethod
    def _strategy_label(strategy_obj: Union[str, Any, None]) -> Optional[str]:
        """Display name for a strategy given as an import path, a module object, or None."""
        if strategy_obj is None:
            return None
        if isinstance(strategy_obj, str):
            return strategy_obj
        return getattr(strategy_obj, "__name__", strategy_obj.__class__.__name__)

    @staticmethod
    def _set_logger_metadata(
        engine: "GameEngine",
        config: Dict[str, Any],
        config_main: str,
        extra_defs: Optional[str],
        red_strategy: Union[str, Any, None],
        blue_strategy: Union[str, Any, None],
    ) -> None:
        """Stamp the run's config/strategy identity onto the logger's metadata."""
        try:
            metadata = engine.logger.get_metadata()
            metadata.update(
                {
                    "config_main": str(config_main),
                    "extra_defs": str(extra_defs) if extra_defs else None,
                    "red_strategy": GameEngine._strategy_label(red_strategy),
                    "blue_strategy": GameEngine._strategy_label(blue_strategy),
                    "max_time": config.get("game", {}).get("max_time"),
                    "game_rule": config.get("game", {}).get("game_rule"),
                }
            )
            engine.logger.set_metadata(metadata)
        except Exception as e:
            warning(f"Failed to set logger metadata: {e}")

    @staticmethod
    def _video_settings(config: Dict[str, Any]) -> Tuple[float, int]:
        """Read (video_fps, video_frames_per_step) from the visualization config."""
        _vis_cfg_rec = (config.get("visualization", {}) or {})
        video_fps_raw = _vis_cfg_rec.get("video_fps", 20)
        try:
            video_fps = float(video_fps_raw)
            if video_fps <= 0:
                raise ValueError("video_fps must be > 0")
        except Exception:
            warning(f"Invalid visualization.video_fps={video_fps_raw}; using default 20")
            video_fps = 20.0

        # Each game step is rendered exactly this many times with alpha 0→1,
        # so every step always produces the same frame count regardless of
        # how fast or slow the wall clock runs.
        video_frames_per_step_raw = _vis_cfg_rec.get("video_frames_per_step", 5)
        try:
            video_frames_per_step = max(1, int(video_frames_per_step_raw))
        except Exception:
            video_frames_per_step = 5
        return video_fps, video_frames_per_step

    @staticmethod
    def _start_video_recording(
        ctx: Any,
        project_root: str,
        video_fps: float,
        video_frames_per_step: int,
    ) -> Tuple[Optional[Any], Optional[str], Optional[Any]]:
        """
        Patch the gamms visual's simulate() to capture frames into a temp MP4.
        Returns (video_writer, video_temp_path, original_simulate) — all None
        if recording could not be started.
        """
        video_writer: Optional[Any] = None
        video_temp_path: Optional[str] = None
        original_visual_method: Optional[Any] = None
        try:
            import imageio.v2 as imageio

            visual_obj = getattr(ctx, "visual", None)
            if visual_obj is None:
                warning("record_video=True but no visual object is available on context.")
            elif not hasattr(visual_obj, "simulate"):
                warning("record_video=True but gamms visual has no simulate(); recording disabled.")
            else:
                original_visual_method = visual_obj.simulate
                video_temp_path = os.path.join(project_root, f".tmp_video_{int(time.time())}.mp4")
                video_writer = imageio.get_writer(video_temp_path, fps=video_fps)
                frame_capture_error_reported = False

                def _capture_frame() -> None:
                    nonlocal frame_capture_error_reported
                    try:
                        img_data = ctx.visual._pygame.surfarray.array3d(ctx.visual._screen)
                        img_data = img_data.transpose([1, 0, 2])
                        video_writer.append_data(img_data)
                    except Exception as e:
                        if not frame_capture_error_reported:
                            warning(f"Frame capture failed during video recording: {e}")
                            frame_capture_error_reported = True

                alpha_update_error_reported = False

                def _patched_simulate() -> None:
                    nonlocal alpha_update_error_reported
                    n = video_frames_per_step
                    # _toggle_waiting_simulation(True) sets _waiting_simulation=True
                    # and _alpha=0 on every dynamic artist, which tells the drawer to
                    # lerp between prev_node_id and current_node_id using _alpha.
                    # _dynamic_artists (not _agent_artists — that attribute doesn't
                    # exist on gamms' PygameVisualizationEngine) mirrors exactly what
                    # the real simulate()/handle_tick() updates.
                    visual_obj._toggle_waiting_simulation(True)
                    visual_obj._simulation_time = 0.0
                    for i in range(n):
                        alpha = (i + 1) / n
                        try:
                            for artist in visual_obj._dynamic_artists.values():
                                artist.data["_alpha"] = alpha
                        except Exception as e:
                            if not alpha_update_error_reported:
                                warning(f"Failed to update animation alpha during video recording: {e}")
                                alpha_update_error_reported = True
                        try:
                            visual_obj.handle_input()
                            visual_obj.handle_single_draw()
                            visual_obj._pygame.display.flip()
                            visual_obj._clock.tick()
                        except Exception:
                            original_visual_method()
                            return
                        _capture_frame()
                    visual_obj._toggle_waiting_simulation(False)
                    visual_obj._simulation_time = 0.0

                setattr(visual_obj, "simulate", _patched_simulate)
                success(f"Video recording enabled "
                        f"({video_fps:.0f} fps × {video_frames_per_step} frames/step "
                        f"= {video_frames_per_step/video_fps:.2f}s per step)")
                return video_writer, video_temp_path, original_visual_method
        except Exception as e:
            warning(f"Failed to start video recording: {e}")
            return None, None, None
        return None, None, None

    @staticmethod
    def _write_json_log(engine: "GameEngine") -> Optional[str]:
        """Write the game's JSON log; returns its filename, or None if the write failed."""
        json_filename: Optional[str] = None
        # Make sure the target directory exists; avoids write errors in the logger
        if hasattr(engine.logger, "path"):
            try:
                os.makedirs(engine.logger.path, exist_ok=True)
            except Exception:
                pass  # non-fatal; logger will throw if it truly cannot write

        # Write a JSON log file (auto-generated name)
        try:
            fname = engine.logger.write_to_file(format="json")  # JSON ensures broad compatibility
            json_filename = fname
            if hasattr(engine.logger, "path"):
                success(f"Log written to: {os.path.join(engine.logger.path, fname)}")
            else:
                success(f"Log file: {fname}")
        except Exception as e:
            warning(f"Failed to write log file: {e}")
        return json_filename

    @staticmethod
    def _finish_video_recording(
        ctx: Any,
        video_writer: Optional[Any],
        video_temp_path: Optional[str],
        original_visual_method: Optional[Any],
        json_filename: Optional[str],
        log_name: Optional[str],
        project_root: str,
    ) -> None:
        """Restore simulate(), close the writer, and move the temp MP4 to its final name."""
        if original_visual_method is not None:
            try:
                setattr(ctx.visual, "simulate", original_visual_method)
            except Exception:
                pass

        if video_writer is not None:
            try:
                video_writer.close()
            except Exception as e:
                warning(f"Failed to finalize video writer: {e}")

        if video_temp_path and os.path.exists(video_temp_path):
            if json_filename:
                video_filename = GameEngine._video_name_from_json(json_filename)
            elif log_name:
                video_filename = f"{log_name}_{int(time.time())}.mp4"
            else:
                video_filename = f"recording_{int(time.time())}.mp4"

            video_output_path = os.path.join(project_root, video_filename)
            try:
                os.replace(video_temp_path, video_output_path)
                success(f"Video written to: {video_output_path}")
            except Exception as e:
                warning(f"Failed to write final video file: {e}")

    @classmethod
    def launch_from_files(
        cls,
        *,
        config_main: str = "output.yaml",
        extra_defs: Optional[str] = "config/game_config.yml",
        red_strategy: Union[str, Any, None] = "test_atk",
        blue_strategy: Union[str, Any, None] = "test_def",
        log_name: Optional[str] = "test_result",
        log_dir: Optional[str] = None,
        set_level: Optional["LogLevel"] = LogLevel.WARNING,
        record_file: bool = False,
        record_video: bool = False,
        vis: bool = True,
        tiff_path: Optional[str] = None,
        show_occlusion_visuals: Optional[bool] = None,
        runtime_type_checks: bool = False,
    ) -> "GameEngine":
        """
        One-liner runner that mirrors the old __main__ behavior but keeps the call-site clean.
        Loads config, builds runtime, assigns strategies, sets up visuals, runs, and returns the engine.

        Args:
            log_name: Name for the log file. If None, no logging will occur.
            record_file: If True, record the game session to a .ggr file. Recording is independent of logging.
            record_video: If True, capture rendered frames in real time and export an MP4 to the repo root.
            vis: If True, use PYGAME visualization. If False, use NO_VIS mode.
            runtime_type_checks: Enable Typeguard checks during the game loop for
                debugging. Setup remains checked in either mode. Explicit policy
                return/action checks and movement validation always remain active.
            show_occlusion_visuals: Overrides the config's `visualization.show_occlusion_visuals`
                (see lib/game/visualization_engine_new.py) — the building-occluded visibility
                polygon/glow is real per-frame geometry, expensive enough to make an interactive
                window choppy. None (default) leaves whatever the config file says (or its own
                default of True) alone; pass True/False to force it regardless of the config,
                e.g. launch_gui.py forces False for smooth interactive play.
        """
        # Lazily import loader/utilities here
        from lib.config.config_loader import ConfigLoader

        cls._warn_unsupported_python()

        if set_level is not None:
            set_log_level(set_level)

        # Load config
        loader = ConfigLoader(config_main)
        if extra_defs:
            loader.load_extra_definitions(extra_defs, force=True)
        config = loader.config_data

        if show_occlusion_visuals is not None:
            config.setdefault("visualization", {})["show_occlusion_visuals"] = show_occlusion_visuals

        if vis and record_video:
            os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "0,0")

        # Build runtime subsystems
        ctx, graph, vis_engine, sensor_engine, agent_engine, interaction_engine, logger = cls.build_runtime(
            config=config,
            graph=None,
            ctx=None,
            root_path=None,
            log_name=log_name,
            log_dir=log_dir,
            vis_engine_kind=None,
            record=record_file,
            vis=vis,
        )

        # Create the unified engine
        engine = cls.from_runtime(ctx, graph, config, agent_engine, interaction_engine, vis_engine, logger)

        # Visuals
        engine.setup_game_visuals(config.get("agents", {}))
        if engine.vis_engine:
            # The HUD wants names; strategies may also arrive as module objects or None.
            engine.vis_engine.set_match_info(
                cls._strategy_label(red_strategy) or "none",
                cls._strategy_label(blue_strategy) or "none",
                config_main, config,
            )
        if tiff_path and engine.vis_engine:
            engine.vis_engine.setup_map_overlay(tiff_path)

        # Strategies
        red_mod, blue_mod = cls.load_strategies(red_strategy, blue_strategy)
        if red_mod or blue_mod:
            engine.assign_strategies(red_mod, blue_mod)

        if engine.logger:
            cls._set_logger_metadata(engine, config, config_main, extra_defs, red_strategy, blue_strategy)

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        video_fps, video_frames_per_step = cls._video_settings(config)

        video_writer: Optional[Any] = None
        video_temp_path: Optional[str] = None
        original_visual_method: Optional[Any] = None
        if record_video:
            if not vis:
                warning("record_video=True ignored because vis=False.")
            else:
                video_writer, video_temp_path, original_visual_method = cls._start_video_recording(
                    ctx, project_root, video_fps, video_frames_per_step
                )

        json_filename: Optional[str] = None
        try:
            # Run
            engine.run_game(runtime_type_checks=runtime_type_checks)
            success(str(engine))  # prints nice summary via __str__

            if engine.logger:
                json_filename = cls._write_json_log(engine)
        finally:
            cls._finish_video_recording(
                ctx, video_writer, video_temp_path, original_visual_method,
                json_filename, log_name, project_root,
            )
        return engine

    # ---------- Original functionality (unchanged logic) ----------

    def setup_game_visuals(self, agent_config: Dict[str, Dict[str, Any]]) -> None:
        if not self.vis_engine:
            return
        try:
            self.vis_engine.setup_agent_visuals(agent_config)
            self.vis_engine.create_buildings()
            self.vis_engine.create_flags(self.flag_config)
            self.vis_engine.create_agent_labels(agent_config)
            self.vis_engine.create_agent_sensor_circles()
            self.vis_engine.setup_hud()
            success("Game visuals initialized")
        except Exception as e:
            error(f"Failed to setup game visuals: {e}")

    def assign_strategies(self, red_strategy_module: Any, blue_strategy_module: Any) -> None:
        try:
            red_configs: Dict[str, Dict[str, Any]] = {}
            blue_configs: Dict[str, Dict[str, Any]] = {}

            for agent_name, agent_controller in self.agent_engine.agents.items():
                if agent_controller.team == "red":
                    red_configs[agent_name] = {"team": agent_controller.team, **agent_controller.to_dict()}
                elif agent_controller.team == "blue":
                    blue_configs[agent_name] = {"team": agent_controller.team, **agent_controller.to_dict()}

            if red_configs and red_strategy_module is not None:
                red_strategies = red_strategy_module.map_strategy(red_configs)
                self.strategies.update(red_strategies)

            if blue_configs and blue_strategy_module is not None:
                blue_strategies = blue_strategy_module.map_strategy(blue_configs)
                self.strategies.update(blue_strategies)

            for agent_name, strategy in self.strategies.items():
                if agent_name in self.agent_engine.agents:
                    agent_controller = self.agent_engine.agents[agent_name]
                    agent_controller.strategy = strategy
                    try:
                        if hasattr(agent_controller.gamms_agent, "register_strategy"):
                            agent_controller.gamms_agent.register_strategy(strategy)
                    except Exception:
                        pass

            success(f"Assigned strategies to {len(self.strategies)} agents")
        except Exception as e:
            error(f"Failed to assign strategies: {e}")
            raise

    def validate_and_execute_movement(self, agent_name: str, target_node: Optional[int]) -> bool:
        agent = self.agent_engine.agents.get(agent_name)
        if not agent or not agent.is_alive():
            return False

        current_node = agent.current_position

        if target_node is None:
            # Explicit "stay"
            return True

        if target_node not in self.graph.nodes():
            warning(f"Agent {agent_name}: Target node {target_node} does not exist")
            return False

        distance_lookup = get_apsp_length_cache(self.graph)
        distance = get_cached_distance(distance_lookup, current_node, target_node)
        if distance is None:
            warning(f"Agent {agent_name}: No path from {current_node} to {target_node}")
            return False
        agent_speed = getattr(agent, "speed", 1)
        if distance > agent_speed:
            warning(f"Agent {agent_name}: Cannot reach node {target_node} from {current_node} " f"(distance: {distance}, speed: {agent_speed})")
            return False

        try:
            agent.update_position(target_node)
            return True
        except Exception as e:
            error(f"Failed to execute movement for {agent_name}: {e}")
            return False

    def execute_agent_strategies(self) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for agent_controller in self.agent_engine.active_agents:
            agent_name = agent_controller.name
            try:
                gamms_agent = agent_controller.gamms_agent
                state = gamms_agent.get_state()
                state.update(
                    {
                        "time": self.time_counter,
                        "payoff": {"red": self.red_payoff_accum, "blue": self.blue_payoff_accum},
                        "name": agent_name,
                        "agent_controller": agent_controller,
                        "team_cache": agent_controller.team_cache,
                        "rule_config": self._rule_config,
                    }
                )

                # Pre-split agent-type sensor payloads into enemies/teammates so
                # strategies never need to do color-string filtering themselves.
                se = self.agent_engine.sensor_engine
                sensors = state.get("sensor", {})
                enemy_team = agent_controller.enemy_team
                own_team = agent_controller.team
                if se is not None and se.agent_type_sensor_names:
                    for sname in se.agent_type_sensor_names:
                        if sname in sensors:
                            sid, payload = sensors[sname]
                            if isinstance(payload, dict):
                                sensors[sname] = (sid, {
                                    "enemies": {n: p for n, p in payload.items() if n.startswith(enemy_team)},
                                    "teammates": {n: p for n, p in payload.items() if n.startswith(own_team)},
                                })

                # Region sensors (docs/sensor_redesign_handoff.md §3.5): split
                # each one's own "detected_agents" into enemies/teammates IN
                # PLACE, keeping region/model/detected_flags intact (unlike the
                # agent-type split above, which replaces the whole payload —
                # region payloads carry more than just agent positions).
                if se is not None and se.region_sensor_names:
                    for sname in se.region_sensor_names:
                        if sname in sensors:
                            sid, payload = sensors[sname]
                            if isinstance(payload, dict) and "detected_agents" in payload:
                                agents = payload["detected_agents"]
                                payload["enemies"] = {n: p for n, p in agents.items() if n.startswith(enemy_team)}
                                payload["teammates"] = {n: p for n, p in agents.items() if n.startswith(own_team)}

                # Consolidate all stationary_* sensor payloads under state["sensor"]["stationary"]:
                #   "detections": list of per-sensor entries (original payloads)
                #   "enemies"/"teammates": flat {name: node_id} aggregated across all sensors,
                #     pre-filtered by team so strategies need no loop or color-string filtering.
                # detected_agents entries come in two shapes depending on which
                # sensor class produced them: StationarySensor's legacy
                # {name: {node_id, distance}} or RegionSensor's flatter
                # {name: node_id} (already split into enemies/teammates above,
                # in which case detected_agents is left untouched — read those
                # instead of re-deriving from it).
                stationary = [
                    sensors[sname][1]
                    for sname in sensors
                    if sname.startswith("stationary_") and not sname.endswith("_region")
                ]
                if stationary:
                    enemies: Dict[str, int] = {}
                    teammates: Dict[str, int] = {}
                    for entry in stationary:
                        if "enemies" in entry or "teammates" in entry:
                            enemies.update(entry.get("enemies", {}))
                            teammates.update(entry.get("teammates", {}))
                            continue
                        for name, data in entry.get("detected_agents", {}).items():
                            node_id = data["node_id"] if isinstance(data, dict) else data
                            if name.startswith(enemy_team):
                                enemies[name] = node_id
                            elif name.startswith(own_team):
                                teammates[name] = node_id
                    sensors["stationary"] = (None, {
                        "detections": stationary,
                        "enemies": enemies,
                        "teammates": teammates,
                        # All towers share one model -> identical table reference;
                        # hoisted here so it's read the same way as everything else
                        # under "stationary" (only present for RegionSensor-backed
                        # towers, not the legacy StationarySensor).
                        "table": stationary[0].get("table", {}),
                        # Combined coverage of every tower, under the same key
                        # every other ranged sensor reports its coverage.
                        "region": frozenset().union(*(entry.get("region", ()) for entry in stationary)),
                    })

                if hasattr(agent_controller, "strategy") and agent_controller.strategy is not None:
                    try:
                        _t0 = time.perf_counter()
                        _result = agent_controller.strategy(state)
                        _dt = time.perf_counter() - _t0
                        if not isinstance(_result, str):
                            raise TypeError(f"strategy must return str, got {type(_result).__name__}")
                        info(f"[t={self.time_counter}][{agent_name}] {_result}")
                        if agent_controller.team == "red":
                            self._red_strategy_time += _dt
                            self._red_strategy_calls += 1
                        else:
                            self._blue_strategy_time += _dt
                            self._blue_strategy_calls += 1
                        action = state.get("action")
                        if not isinstance(action, int):
                            raise TypeError(f"strategy must set state['action'] to int, got {type(action).__name__}")
                        actions[agent_name] = action
                    except Exception as e:
                        error(f"Strategy execution failed for {agent_name}: {e}")
                        traceback.print_exc()
                        actions[agent_name] = agent_controller.current_position
                        if agent_controller.team == "red":
                            self._red_strategy_errors += 1
                        else:
                            self._blue_strategy_errors += 1
                else:
                    if self.vis_engine and hasattr(self.vis_engine, "get_human_input"):
                        action = self.vis_engine.get_human_input(agent_name, state)
                        actions[agent_name] = action or agent_controller.current_position
                    else:
                        actions[agent_name] = agent_controller.current_position
            except Exception as e:
                error(f"Error processing strategy for {agent_name}: {e}")
                actions[agent_name] = agent_controller.current_position
        return actions

    def process_movements(self, actions: Dict[str, int]) -> None:
        for agent_name, target_node in actions.items():
            if agent_name in self.agent_engine.agents:
                self.validate_and_execute_movement(agent_name, target_node)

    def compute_payoff(self, red_captures: int, blue_captures: int, red_killed: int, blue_killed: int) -> Tuple[float, float]:
        payoff_config = self.game_config.get("payoff_model", {})
        model = payoff_config.get("model", "zero_sum")

        default_constants = {"red_capture": 1, "blue_capture": 1, "red_killed": 0.5, "blue_killed": 0.5}
        constants = {**default_constants, **payoff_config.get("constants", {})}

        red_capture_reward = constants["red_capture"]
        blue_capture_reward = constants["blue_capture"]
        red_kill_penalty = constants["red_killed"]
        blue_kill_penalty = constants["blue_killed"]

        step_red_capture = 0.0
        step_red_tag = 0.0
        step_red_discover = 0.0

        if model == "zero_sum" or model == "zero_sum_reward":
            step_red_capture = red_capture_reward * red_captures
            step_red_tag = -red_kill_penalty * red_killed
            if len(self.discovered_flags) > self.discovered_flags_count:
                newly_discovered = len(self.discovered_flags) - self.discovered_flags_count
                step_red_discover = newly_discovered * 0.1
                self.discovered_flags_count = len(self.discovered_flags)

            red_payoff = step_red_capture + step_red_tag + step_red_discover
            blue_payoff = -red_payoff
        elif model == "non_zero_sum":
            step_red_capture = red_capture_reward * red_captures
            step_red_tag = -red_kill_penalty * red_killed
            red_payoff = step_red_capture + step_red_tag
            blue_payoff = blue_capture_reward * blue_captures - blue_kill_penalty * blue_killed
        else:
            warning(f"Unknown payoff model: {model}. Using zero_sum.")
            step_red_capture = red_capture_reward * red_captures - blue_capture_reward * blue_captures
            step_red_tag = -red_kill_penalty * red_killed + blue_kill_penalty * blue_killed
            red_payoff = step_red_capture + step_red_tag
            blue_payoff = -red_payoff

        self.red_capture_reward += step_red_capture
        self.red_tag_penalty += step_red_tag
        self.red_discover_reward += step_red_discover

        self.step_payoff_breakdown = {
            "red": {
                "capture": step_red_capture,
                "tag": step_red_tag,
                "discover": step_red_discover,
                "total": red_payoff,
            },
            "blue": {"total": blue_payoff},
        }

        return red_payoff, blue_payoff

    def check_termination(self) -> Optional[str]:
        reason = self._termination_reason()
        if reason == "time":
            info(f"Game terminated: Maximum time ({self.max_time}) reached")
            return reason
        if reason == "red_eliminated":
            info("Game terminated: All red team agents eliminated")
            return reason
        if reason == "blue_eliminated":
            info("Game terminated: All blue team agents eliminated")
            return reason
        return None

    def _termination_reason(self) -> Optional[str]:
        if self.time_counter >= self.max_time:
            return "time"

        remaining_red = len(self.agent_engine.get_active_agents_by_team("red"))
        remaining_blue = len(self.agent_engine.get_active_agents_by_team("blue"))

        if remaining_red == 0:
            return "red_eliminated"

        if remaining_blue == 0:
            return "blue_eliminated"

        return None

    def _maybe_render_dry_run_frame(self, reason: Optional[str]) -> None:
        if reason not in ("red_eliminated", "blue_eliminated"):
            return
        if not self.vis_engine:
            return
        try:
            self.vis_engine.update_display()
        except Exception as e:
            warning(f"Dry-run frame render failed: {e}")

    def _build_agent_survival_records(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        end_time = self.time_counter
        for ctrl in self.agent_engine.all_agents:
            name = ctrl.name
            death_time = self._agent_death_time.get(name)
            observed = death_time is not None
            survival_time = max(0, (death_time if observed else end_time))

            records.append(
                {
                    "agent_name": name,
                    "team": ctrl.team,
                    "start_node": ctrl.start_node_id,
                    "death_time": death_time,
                    "censored": not observed,
                    "survival_time": survival_time,
                }
            )
        return records

    def _update_first_event_times(self, t: int, capture_details, tagging_details, new_discoveries) -> None:
        if self._first_capture_time is None and capture_details:
            self._first_capture_time = t
        if self._first_tag_time is None and tagging_details:
            self._first_tag_time = t
        if self._first_discover_time is None and new_discoveries:
            self._first_discover_time = t

    def _record_deaths(self, time_value: int, alive_before: Set[str]) -> None:
        alive_after = {agent.name for agent in self.agent_engine.get_active_agents()}
        for name in alive_before - alive_after:
            self._agent_death_time.setdefault(name, time_value)

    def log_game_state(
        self,
        step_red_caps: int = 0,
        step_blue_caps: int = 0,
        step_red_killed: int = 0,
        step_blue_killed: int = 0,
        capture_details: Optional[List] = None,
        tagging_details: Optional[List] = None,
        discovered_flags: Optional[Set[int]] = None,
    ) -> None:
        if not self.logger:
            return

        agent_positions: Dict[str, int] = {}
        for agent_controller in self.agent_engine.all_agents:
            if agent_controller.is_alive():
                agent_positions[agent_controller.name] = agent_controller.current_position

        log_data = {
            "agents": agent_positions,
            "payoff": {"red": self.red_payoff_accum, "blue": self.blue_payoff_accum},
            "payoff_step_components": self.step_payoff_breakdown,
            "payoff_cumulative_components": {
                "red": {
                    "capture": self.red_capture_reward,
                    "tag": self.red_tag_penalty,
                    "discover": self.red_discover_reward,
                    "total": self.red_payoff_accum,
                },
            },
            "red_captures": self.red_captures,
            "blue_captures": self.blue_captures,
            "red_agent_killed": step_red_killed,
            "blue_agent_killed": step_blue_killed,
            "total_tags": len(tagging_details or []),
            "tagging_details": tagging_details or [],
            "capture_details": capture_details or [],
            "discovered_flags_this_step": sorted(list(discovered_flags or set())),
            "discovered_flags_cumulative": sorted(list(self.discovered_flags)),
            "time": self.time_counter,
        }

        self.logger.log_data(log_data, self.time_counter)

    def _feed_hud_events(self, capture_details, tagging_details, discovered_flags) -> None:
        """Send game events and payoff breakdown to the HUD overlay."""
        if not self.vis_engine:
            return
        RED = (200, 50, 50)
        BLUE = (50, 50, 200)
        GREEN = (50, 180, 50)

        for agent_name, _agent_team, flag_node, *_ in (capture_details or []):
            self.vis_engine.add_hud_event(f"{agent_name} captured Flag {flag_node}", GREEN)

        for red_name, blue_name, outcome, *_ in (tagging_details or []):
            if "both" in outcome:
                self.vis_engine.add_hud_event(f"{blue_name} tagged {red_name} ({outcome})", BLUE)
            elif "red" in outcome:
                self.vis_engine.add_hud_event(f"{blue_name} tagged {red_name}", BLUE)
            else:
                self.vis_engine.add_hud_event(f"{red_name} tagged {blue_name}", RED)

        for flag_id in (discovered_flags or set()):
            self.vis_engine.add_hud_event(f"Flag {flag_id} discovered", GREEN)

        self.vis_engine.update_hud_payoff(
            total=self.red_payoff_accum,
            tag=self.red_tag_penalty,
            capture=self.red_capture_reward,
            discover=self.red_discover_reward,
        )

    def run_single_step(self) -> bool:
        try:
            actions = self.execute_agent_strategies()
            self.process_movements(actions)

            if self.vis_engine:
                self.vis_engine.update_display()

            alive_before = {a.name for a in self.agent_engine.get_active_agents()}
            # interaction_engine shares self.discovered_flags and adds this step's
            # finds to it inside step(), so take the "before" view first.
            discovered_before = set(self.discovered_flags)

            (
                step_red_caps,
                step_blue_caps,
                step_red_killed,
                step_blue_killed,
                remaining_red,
                remaining_blue,
                capture_details,
                tagging_details,
                step_discovered_flags,
            ) = self.interaction_engine.step(self.time_counter)
            self._record_deaths(self.time_counter, alive_before)

            self.red_captures += step_red_caps
            self.blue_captures += step_blue_caps
            self.red_killed += step_red_killed
            self.blue_killed += step_blue_killed
            new_discoveries = step_discovered_flags - discovered_before
            self.discovered_flags.update(step_discovered_flags)
            self._update_first_event_times(self.time_counter, capture_details, tagging_details, new_discoveries)

            # Visualize flag captures
            if self.vis_engine and capture_details:
                for agent_name, agent_team, flag_node, *_ in capture_details:
                    self.vis_engine.mark_flag_captured(agent_name, agent_team, flag_node)

            red_payoff, blue_payoff = self.compute_payoff(step_red_caps, step_blue_caps, step_red_killed, step_blue_killed)
            self.red_payoff_accum += red_payoff
            self.blue_payoff_accum += blue_payoff

            self._feed_hud_events(capture_details, tagging_details, new_discoveries)

            self.log_game_state(
                step_red_caps,
                step_blue_caps,
                step_red_killed,
                step_blue_killed,
                capture_details,
                tagging_details,
                discovered_flags=new_discoveries,
            )

            reason = self.check_termination()
            if reason:
                self._maybe_render_dry_run_frame(reason)
                return False

            return True
        except Exception as e:
            error(f"Error in game step {self.time_counter}: {e}")
            traceback.print_exc()
            return False

    def run_game(self, *, runtime_type_checks: bool = False) -> Tuple[float, float, int, int, int, int, int]:
        """Run with optional Typeguard diagnostics, restoring checks on exit.

        Suppression covers policy calls too and is process-wide while active;
        concurrent games should use separate processes, not threads.
        """
        with nullcontext() if runtime_type_checks else suppress_type_checks():
            return self._run_game()

    def _run_game(self) -> Tuple[float, float, int, int, int, int, int]:
        try:
            self.is_running = True
            self.game_terminated = False
            self.step_payoff_breakdown = self._empty_step_payoff_breakdown()
            self._agent_death_time = {}
            self._first_tag_time = None
            self._first_capture_time = None
            self._first_discover_time = None
            self._red_strategy_time = 0.0
            self._blue_strategy_time = 0.0
            self._red_strategy_calls = 0
            self._blue_strategy_calls = 0
            self._red_strategy_errors = 0
            self._blue_strategy_errors = 0

            info(f"Starting game with max time: {self.max_time}")

            alive_before = {a.name for a in self.agent_engine.get_active_agents()}
            init_discovered_before = set(self.discovered_flags)  # see the main loop: step() mutates the shared set

            (
                init_red_caps,
                init_blue_caps,
                init_red_killed,
                init_blue_killed,
                remaining_red,
                remaining_blue,
                capture_details,
                tagging_details,
                init_discovered_flags,
            ) = self.interaction_engine.step(self.time_counter)
            self._record_deaths(self.time_counter, alive_before)

            self.red_captures += init_red_caps
            self.blue_captures += init_blue_caps
            self.red_killed += init_red_killed
            self.blue_killed += init_blue_killed
            init_new_discoveries = init_discovered_flags - init_discovered_before
            self.discovered_flags.update(init_discovered_flags)
            self._update_first_event_times(self.time_counter, capture_details, tagging_details, init_new_discoveries)

            # Visualize flag captures at t=0
            if self.vis_engine and capture_details:
                for agent_name, agent_team, flag_node, *_ in capture_details:
                    self.vis_engine.mark_flag_captured(agent_name, agent_team, flag_node)

            red_payoff, blue_payoff = self.compute_payoff(init_red_caps, init_blue_caps, init_red_killed, init_blue_killed)
            self.red_payoff_accum += red_payoff
            self.blue_payoff_accum += blue_payoff

            self._feed_hud_events(capture_details, tagging_details, init_new_discoveries)

            self.log_game_state(
                init_red_caps,
                init_blue_caps,
                init_red_killed,
                init_blue_killed,
                capture_details,
                tagging_details,
                discovered_flags=init_new_discoveries,
            )

            reason = self.check_termination()
            if reason:
                self._maybe_render_dry_run_frame(reason)
                self.game_terminated = True
                return (
                    self.red_payoff_accum,
                    self.blue_payoff_accum,
                    self.time_counter,
                    self.red_captures,
                    self.blue_captures,
                    self.red_killed,
                    self.blue_killed,
                )

            while self.is_running and not self.game_terminated:
                self.time_counter += 1
                if not self.run_single_step():
                    break

            self.game_terminated = True
            success(f"Game completed at time {self.time_counter}")

            return (
                self.red_payoff_accum,
                self.blue_payoff_accum,
                self.time_counter,
                self.red_captures,
                self.blue_captures,
                self.red_killed,
                self.blue_killed,
            )

        except KeyboardInterrupt:
            warning("Game interrupted by user")
            self.is_running = False
            return (
                self.red_payoff_accum,
                self.blue_payoff_accum,
                self.time_counter,
                self.red_captures,
                self.blue_captures,
                self.red_killed,
                self.blue_killed,
            )
        except Exception as e:
            error(f"Fatal error in game loop: {e}")
            traceback.print_exc()
            raise
        finally:
            if self.logger:
                self.logger.finalize(
                    red_payoff=self.red_payoff_accum,
                    blue_payoff=self.blue_payoff_accum,
                    time_value=self.time_counter,
                    red_captures=self.red_captures,
                    blue_captures=self.blue_captures,
                    red_killed=self.red_killed,
                    blue_killed=self.blue_killed,
                    survival_records=self._build_agent_survival_records(),
                    payoff_components={
                        "capture": self.red_capture_reward,
                        "tag": self.red_tag_penalty,
                        "discover": self.red_discover_reward,
                    },
                )

    def stop_game(self) -> None:
        self.is_running = False

    def get_game_state(self) -> Dict[str, Any]:
        return {
            "time": self.time_counter,
            "running": self.is_running,
            "terminated": self.game_terminated,
            "payoffs": {"red": self.red_payoff_accum, "blue": self.blue_payoff_accum},
            "captures": {"red": self.red_captures, "blue": self.blue_captures},
            "killed": {"red": self.red_killed, "blue": self.blue_killed},
            "remaining_agents": {
                "red": len(self.agent_engine.get_active_agents_by_team("red")),
                "blue": len(self.agent_engine.get_active_agents_by_team("blue")),
            },
        }

    def __str__(self) -> str:
        state = "running" if self.is_running else "stopped"
        return (
            f"GameEngine(time={self.time_counter}, state={state}, "
            f"red_payoff={self.red_payoff_accum:.2f}, blue_payoff={self.blue_payoff_accum:.2f}, "
            f"breakdown={{capture:{self.red_capture_reward:.2f}, "
            f"tag:{self.red_tag_penalty:.2f}, discover:{self.red_discover_reward:.2f}}})"
        )


# ----------------------- Clean __main__ -----------------------

if __name__ == "__main__":
    # Old long block replaced by a single high-level call.
    # You can override modules/paths via CLI later if desired.
    result = GameEngine.launch_from_files(
        config_main="output.yaml",
        extra_defs="config/game_config.yml",
        red_strategy="test_atk",
        blue_strategy="test_def",
        log_name="test_result",
        set_level=LogLevel.WARNING,
    )
    print(result)
