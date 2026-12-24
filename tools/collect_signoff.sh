#!/usr/bin/env bash
# Run from the repo in WSL. Fetch completed jobs independently.
set -eu
cli=/opt/colab/bin/colab
out=build/signoff_queue
mkdir -p "$out"
cat >"$out/archive.py" <<'PY'
from pathlib import Path
import tarfile
for root in Path('/content').glob('signoff_*3'):
    print(root.name,(root/'status').read_text().strip())
    for done in root.glob('job*.exit'):
        idx=int(done.stem[3:])
        design=('vec_add_fp32','rmsnorm_lut')[idx] if root.name=='signoff_sky3' else 'build/c2_sram16_maglef'
        archive=root/(done.stem+'.tgz')
        if not archive.exists():
            with tarfile.open(archive.with_suffix('.partial'),'w:gz') as tar:
                for path in [done,done.with_suffix('.log'),root/design/'config.json']:
                    if path.exists(): tar.add(path,arcname=path.relative_to(root))
                for run in (root/design/'runs').glob('*repair3'):
                    for name in ['resolved.json','final']:
                        path=run/name
                        if path.exists(): tar.add(path,arcname=path.relative_to(root))
            archive.with_suffix('.partial').rename(archive)
        print('READY',archive.name)
PY
for round in {1..288}; do
    for pdk in sky gf; do
        session=neonb5
        count=2
        if [[ $pdk == gf ]]; then session=neonb5gf; count=1; fi
        dir=$out/$pdk
        mkdir -p "$dir"
        [[ -f $dir/complete ]] && continue
        date
        timeout 180 "$cli" exec -s "$session" --timeout 150 -f "$out/archive.py" >"$dir/state" || continue
        cat "$dir/state"
        for ((i=0;i<count;i++)); do
            f=job$i.tgz
            [[ -f $dir/$f ]] && continue
            grep -q "READY $f" "$dir/state" || continue
            if timeout 600 "$cli" download -s "$session" "/content/signoff_${pdk}3/$f" "$dir/$f.part" &&
                tar -tzf "$dir/$f.part" >/dev/null; then
                mv "$dir/$f.part" "$dir/$f"
            fi
        done
        if [[ -s $dir/job0.tgz && ( $count == 1 || -s $dir/job1.tgz ) ]]; then touch "$dir/complete"; fi
    done
    if [[ -f $out/sky/complete && -f $out/gf/complete ]]; then exit 0; fi
    sleep 300
done
exit 1
