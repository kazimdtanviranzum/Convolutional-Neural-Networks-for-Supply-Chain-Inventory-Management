import sys, time, pickle, json
from common import *
name, sd = sys.argv[1], int(sys.argv[2]); out = sys.argv[3]
t0 = time.time(); p = P(name)
agent = PPOProduction(p, seed=sd); agent.train(n_iters=120, seed=sd)
pickle.dump(agent, open(out, "wb"))
r = evaluate(agent, p); print(name, sd, round(r["mean_cost"], 2), "train_s", round(time.time() - t0, 1), flush=True)
json.dump(dict(train_s=time.time()-t0), open(out + ".json", "w"))
