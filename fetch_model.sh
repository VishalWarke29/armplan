#!/bin/sh
# Gets the Franka Panda model (Apache-2.0) from MuJoCo Menagerie into third_party/.
set -e
mkdir -p third_party && cd third_party
[ -d menagerie ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie menagerie
(cd menagerie && git sparse-checkout set franka_emika_panda)
ln -sfn menagerie/franka_emika_panda franka_emika_panda
echo "model in third_party/franka_emika_panda"
