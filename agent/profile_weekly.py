"""Measure non-overlapping stages of an unmodified run of the weekly pilot."""
from collections import Counter
import json
from time import perf_counter

import mac_pilot

def main():
    seconds = Counter()
    counts = []
    def wrap(name):
        operation = getattr(mac_pilot, name)
        def timed(*args, **kwargs):
            t = perf_counter()
            result = operation(*args, **kwargs)
            seconds[name] += perf_counter() - t
            if name == "fit":
                _,_,_,_,maturities = args[0]
                counts.append(int(sum(maturities < args[1])))
            return result
        setattr(mac_pilot,name,timed)
    for name in ("inputs","make_weeks","logged","fit","evaluate","summarize"):
        wrap(name)
    start = perf_counter()
    mac_pilot.main()
    total = perf_counter()-start
    seconds["other_including_serialization"] = total-sum(seconds.values())
    result = dict(total_seconds=total, seconds=dict(seconds), annual_seed_fits=len(counts),
                  dated_rows_per_fit=[min(counts),max(counts)], features=15, actions=8,
                  models_per_fit=3, sequential_target_updates_after_initial_fit=14)
    print(json.dumps(result,indent=2))
    (mac_pilot.ROOT/"results/weekly_repair").mkdir(exist_ok=True)
    (mac_pilot.ROOT/"results/weekly_repair/profile.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
