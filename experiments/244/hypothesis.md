# Base to Instruct cache transfer
On 230 training pairs only, transplant the space-position K and V
from base into Instruct for layers 0–9, 10–19 or 20–29. Hold the
generated Instruct tens fixed. Control by permuting feature channels
in each donor KV head with one shared permutation per third (24401
plus first layer). Require at least two more exact hits than each
intact donor, the 233 probability mixture and the matching control,
plus a hit missed by all three natural baselines. Rank by hits then
earlier third. Report unique outputs and largest output share.
If no candidate passes, change tasks before further attribution.
