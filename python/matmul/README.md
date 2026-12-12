# Tiled CUDA matrix multiplication

From this folder, use Python 3.12 and `python -m pip install -r requirements.txt`.
For the CPU simulator set `NUMBA_ENABLE_CUDASIM=1` before launching Python.
For a compatible CUDA 13 GPU install `python -m pip install "numba-cuda[cu13]==0.30.4"`
and unset that variable. Run `python -m pytest -q` in either environment.

```sh
python -c "import numpy as np; np.save('a.npy', np.arange(27,dtype='f4').reshape(3,9)); np.save('b.npy', np.ones((9,2),'f4'))"
python product.py a.npy b.npy result.npy
python -c "import numpy as np; print(np.load('result.npy'))"
```

Each output column contains 36, 117 and 198. Use new file names for each
run. The product command creates its destination exclusively. Inputs must be
finite native float32 NPY v1 matrices, with each dimension from 1 to 1024.
Use small sizes in simulation. Each 8×8 block cooperatively loads two shared
tiles. Threads outside the result contribute zero padding and reach both
barriers, including the last partial tile. Tests compare against NumPy using
float32 tolerances. This example makes no throughput claim.