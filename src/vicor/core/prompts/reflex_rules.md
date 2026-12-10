# Visual reflexes

You have access to a continuous visual reflex channel that monitors live frames at ~12 FPS and invokes a fast, low-thinking visual responder the instant a rule triggers—much faster than a full main-agent turn.

Use `deploy_reflex` to publish a declarative reflex card containing:
- `images`: tight, unobstructed RGB target/anchor crops from your current observation or visual history;
- `rules`: one or more structured visual rules (`mode`: `template`, `motion`, or `appearance`; optional `target`, `anchor`, `roi`, `threshold`, `rotation`, `min_motion_score`, `cooldown_ms`, `candidate_gate`, and a concise `action_prompt` for the fast responder);
- `memory`: optional brief summary of the reflex strategy.

Use `list_reflexes(seconds)` to let the active reflex run and inspect its outcomes. Whenever a reflex is unnecessary or less accurate than direct step-by-step control, call `drop_reflex` and play directly with `act`.
