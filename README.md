# Hyperspectral Target Detection

Finds weak targets in a hyperspectral image, first one pixel at a time with the ACE detector, and then by asking if the neighboring pixels agree.

![Detections with ACE alone and with neighbors](results/main.png)

There are 15 weak targets mixed into this real scene. Both sides find 80 percent of the target pixels. ACE alone gives 267 false alarms, and using the neighbors gives 21.

## The idea

A real object covers a patch of pixels that touch each other. A false alarm is often just one pixel. So, turn each ACE score into a probability, and multiply it by the probability that at least three neighbors in a row, going around the pixel, are targets too.

![Target pixels found](results/fig_results.png)

The plots show the target pixels found at one false alarm in 10,000 pixels. The neighbors help when the target is weak and at least 2 pixels wide. A target that is only one pixel wide is thrown away with the false alarms, so keep the ACE map if your targets can be that small.

## Data

The scene is from the MUUFL Gulfport data set, which is not included here. Download these two files from [GatorSense/MUUFLGulfport](https://github.com/GatorSense/MUUFLGulfport/tree/master/MUUFLGulfportDataCollection) and put them in a folder named `data`:

- `muufl_gulfport_campus_w_lidar_1.mat`
- `tgt_img_spectra.mat`

If you use the data, cite their report:

> P. Gader, A. Zare, R. Close, J. Aitken, G. Tuell, "MUUFL Gulfport Hyperspectral and LiDAR Airborne Data Set," University of Florida, Gainesville, FL, Tech. Rep. REP-2013-570, Oct. 2013.

## Files

- `hsi_demo.m`: the whole method in one script, for MATLAB or GNU Octave. Start here.
- `hsi_tools.py`: ACE detector, neighbor rule, and scoring.
- `experiments.py`: targets of different strengths and sizes, 30 trials each.
- `real_panels.py`: scores the real cloth panels in the scene.
- `make_figures.py`: makes the figures and the animation. Run `experiments.py` first.
- `results/`: figures, animation, and saved numbers.

The Python files need the packages in `requirements.txt`.

## Reference

S. Kraut, L. L. Scharf, and L. T. McWhorter, "Adaptive subspace detectors," *IEEE Transactions on Signal Processing*, vol. 49, no. 1, pp. 1-16, 2001.

## License

MIT. The data set has its own license.
