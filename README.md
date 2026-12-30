# Demos & Turorials for Torch7.

All the demos/tutorials provided in this repo require Torch7 to be installed,
as well as some extra (3rd-party) packages.

## Install

### Torch7

Follow instructions on: [Torch7's homepage](http://www.torch.ch/).

### 3rd-party packages

Different demos/tutorials rely on different 3rd-party packages. If a demo
crashes because it can't find a package then simply try to install it using 
luarocks:

``` sh
$ luarocks install image    # an image library for Torch7
$ luarocks install nnx      # lots of extra neural-net modules
$ luarocks install camera   # a camera interface for Linux/MacOS
$ luarocks install ffmpeg   # a video decoder for most formats
$ ...
```

A complete list of packages can be obtained by doing:

``` sh
$ luarocks list
```

or checking out [this page](http://htmlpreview.github.io/?https://github.com/torch/rocks/blob/master/index.html).

## Tutorials

https://github.com/torch/tutorials

## Credits

These demos were slowly put together by: Clement Farabet & Roy Lowrance and e-lab

## Running with Ravi

The `suravi` folder has what is needed to run the examples with Ravi or Lua 5.3 and the
Torch7 libraries of [Suravi](https://github.com/dibyendumajumdar/Suravi):

* `run.lua` starts an example in the way the `th` shell did.
* `gendata.lua` makes small synthetic datasets. The original downloads are gone, and the real
  data can be used instead if you have it, as existing files are kept.
* The other files are small stand-ins for packages that Suravi does not have. If the real package
  is installed, it is used instead.

There are no plots and no image display.

Make the datasets once, then run an example from its own folder:

```
ravi suravi/gendata.lua
cd train-on-cifar
ravi ../suravi/run.lua train-on-cifar.lua -model linear -epochs 2
```

The training examples run without end unless the number of epochs is given
(`--epochs` for `train-a-digit-classifier` and `train-face-detector`, `-epochs` for the others).

These examples run: `linear-regression`, `logistic-regression`, `tensors`, `profiling` (CPU),
`train-a-digit-classifier`, `train-face-detector`, `train-on-cifar`, `train-on-housenumbers` and `load-data`.
The others need Qt, a camera, CUDA, or packages that have no stand-in. `person-detector` training
has not been tried, as its dataset is missing.

`char-gpt` is new in this repository: a small GPT that learns to write text character by
character, written with the `autodiff` package of Suravi. It needs no dataset and is run
directly (`lua train.lua` in its folder); see its [README](char-gpt/README.md).
