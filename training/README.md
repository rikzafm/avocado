# Reproduce the v2 experiments

Run in PowerShell from the project root. Uses the app's Python 3.12 environment and the RX 9070 XT OpenCL driver. The first run downloads ImageNet weights through Keras. The original Xavier and Indonesian checkpoints come from the archive below. Keep the previous run's v2 folder separately if you need its artifacts, as rerunning replaces them.

```powershell
$env:AVOCADO_ARCHIVE = 'D:\Downloads\Avocado Model.zip'
python -m pip install --target training/deps --python-version 3.12 --only-binary=:all: pyopencl==2026.1.5 opencv-python-headless==5.1.0.95
$py = '.venv\Scripts\python.exe'
& $py training/radeon.py
& $py training/match.py
& $py training/groups.py 12
& $py training/features.py
& $py training/train.py
& $py training/tune.py
& $py training/texture.py extract
& $py training/texture.py
& $py training/evaluate.py
& $py training/similarity.py
& $py training/review.py
& $py training/weighted.py
& $py training/stability.py
```

Check exit status after each command. The GPU test compares ten optimization steps with NumPy. Matching uses OpenCV SIFT and geometric verification. The manifest records the source, label, SHA-256, group and fold. Fold -1 indicates an excluded row or a historical test image. The feature caches include all images in manifest order. Training and feature normalization use only the current training indices. Regenerate caches and the manifest together after any change to source files.

The GPU trains three-way softmax heads using full-batch momentum, L2 regularization, and inverse square-root frequency weights. TensorFlow runs the frozen backbones and convolution fine-tuning on CPU. The latter uses a cached 7 × 7 × 160 representation, frozen batch normalization and Adam. The tuning loop compares six epochs by cross-validation, then refits for the selected number of epochs if that model wins. The texture experiment pools several intermediate layers and uses the same GPU trainer. All experiments rank by average fold macro F1 and break ties with pooled accuracy.

Use the saved Keras model for continued training. The FP16 export expects raw RGB float32 pixels at 224 × 224 with class order Matang, Mentah, TerlaluMatang. See selection.json for the number of views. With three views, average probabilities for the full image and 95% and 90% center crops. The evaluation script checks a disposable Flask app and SQLite database. It never installs the candidate into the running app.

The last four commands are follow-up checks for this run. They compare nonlinear prototype similarities and reliability weighting, generate a review queue of possible label conflicts, and repeat grouped validation for the selected four-block model with three different fold assignments. They do not replace the exported candidate.
