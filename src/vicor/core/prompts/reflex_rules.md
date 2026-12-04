# Visual reflexes

You have access to a continuous visual reflex channel that monitors live frames at ~12 FPS and invokes a fast, low-thinking visual responder the instant a rule triggers—much faster than a full main-agent turn.

Use `set_reflex` to bind tight, unobstructed target crops in `images` and declare rules with `await api.run_rules(rules)`, and use `list_reflexes(seconds)` to let the active reflex run and inspect its outcomes. Whenever a reflex is unnecessary or less accurate than direct step-by-step control, call `drop_reflex` and play directly with `act`.
