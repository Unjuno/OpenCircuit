# Better likelihood on the weaker receiver without paired gain

Base solved 11/128 vs one each for Instruct, mean, selected and
control. Transfer reduced Instruct NLL by 0.219 nats/token [0.196,
0.243] and beat control by 0.184 [0.163,0.207], but trailed base by
0.824 and mean by 0.421. The primary criterion failed.

Relative to Instruct, selected transfer rescued five queries and
damaged two. It solved 4 first and 27 last queries vs 1 and 27.
Compared with base it gained six but lost 54. Only one query was
unavailable to either donor, mean and control. Even oracle selection
per query stayed at 13 paired hits with or without the selected path.
There is little evidence for training a larger gate on this menu.

Raw prompts may disadvantage Instruct. Related checkpoints may offer
redundant effects, and a half-strength logit difference may sharpen
likely tokens without correcting the top prediction. Keep the stronger
base as receiver and test the opposite direction on fresh tables.
