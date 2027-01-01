from pathlib import Path
import json, re
trace = []
summaries = []
for row in Path('result.log').read_text().splitlines():
    if row.startswith('threshold '):
        t=float(row.split()[1])
        trace=[]
    if re.match(r'^(a|b|reset) \d+ (LISTEN|SPEAK) ',row):
        k,i,action,prob,why=row.split()
        trace.append((k,int(i),action,float(prob),why))
    if row.startswith('{"threshold":'):
        summary=json.loads(row)
        assert t == summary['threshold'] and len(trace)==52
        for arm, steps in zip(('off','on'),(trace[:26],trace[26:])):
            for name, length in [('a',13),('b',3),('reset',10)]:
                part=[x for x in steps if x[0]==name]
                assert [x[1] for x in part]==list(range(length))
                decisions=[x[2] for x in part]
                first=decisions.index('SPEAK') if 'SPEAK' in decisions else None
                assert summary[arm][name]=={'decisions':decisions,'first_speak':first}
                print(t,arm,name,''.join(x[0] for x in decisions),first)
        pairs=list(zip(trace[:26],trace[26:]))
        print('Action mismatches',[(a[:3],b[:3]) for a,b in pairs if a[:3]!=b[:3]])
        print('Max probability delta',max(abs(a[3]-b[3]) for a,b in pairs))
        print('unit 6', [(a[0],a[3],b[3]) for a,b in pairs if a[1]==6])
        summaries.append(summary)
assert len(summaries)>=2
