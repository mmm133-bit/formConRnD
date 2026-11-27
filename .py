import json
h = json.load(open("runs/displacement_based/history.json"))
for r in h:
    if 'eval_return' in r:
        print(r['iter'], r['eval_return'], r['eval_success'], r.get('eval_final_err'))