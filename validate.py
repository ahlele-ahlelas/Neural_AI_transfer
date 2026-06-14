"""Sanity-check the generated notebook: every code cell must compile."""
import json
nb = json.load(open('AI_NST_Advanced_Colab.ipynb', encoding='utf-8'))
ok = True
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    out = []
    for l in c['source'].split('\n'):
        s = l.lstrip()
        if s.startswith(('!', '%')):
            out.append('pass  # shell')
        elif '#@param' in l:
            out.append(l.split('#@param')[0].rstrip())
        else:
            out.append(l)
    try:
        compile('\n'.join(out), '<cell %d>' % i, 'exec')
    except SyntaxError as e:
        ok = False
        print('SYNTAX ERR cell', i, '->', e)
print('all code cells compile:', ok)
