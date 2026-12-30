# Donor query and output projection slices
At each digit decision splice 64 rows per selected query and 64
columns per output projection, before rotary embedding and after
attention respectively. Use the host residual stream, grouped K/V,
past and future caches and 254 scales throughout. Forward hooks
compute replacement projections without editing either checkpoint.
The random control uses the same eight random indices each time.
Each CSV contains nine IDs each for gold, scaled host, selected
import and random import. Replay verifies host identity against 259.
