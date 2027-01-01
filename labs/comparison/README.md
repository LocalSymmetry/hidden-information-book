# When a hidden layer adds nothing

[Read the example in Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#a-trained-network-with-a-blind-spot) · [All ninety fits](results.json)

Two images of different handwritten digits go in as a difference, A minus B. The network says whether A shows the larger digit. Swapping the images negates the input and must reverse the answer.

A bias-free hidden layer of ReLU, SiLU or GELU units computes a linear function plus an even one. The even part gives both orders of a pair the same push, so it cannot lower the loss when both orders appear. We predicted from this that those networks would only match logistic regression. They did, on all ten starts. We expected the other four networks to do better. The size of the gap is a measurement.

| Model | Weights | Median log loss | Range over ten starts |
|---|---:|---:|---:|
| Logistic regression | 64 | 0.427 | 0.426 to 0.429 |
| 64 ReLU, no bias | 4,160 | 0.429 | 0.428 to 0.431 |
| 256 ReLU, no bias | 16,640 | 0.430 | 0.428 to 0.430 |
| 64 SiLU, no bias | 4,160 | 0.429 | 0.428 to 0.430 |
| 64 GELU, no bias | 4,160 | 0.429 | 0.428 to 0.430 |
| 64 ReLU with biases | 4,225 | 0.227 | 0.216 to 0.237 |
| Two ReLU layers of 48 and 22, no bias | 4,150 | 0.186 | 0.176 to 0.194 |
| 64 tanh, no bias | 4,160 | 0.190 | 0.186 to 0.196 |
| 32 SwiGLU, no bias | 4,128 | 0.182 | 0.176 to 0.185 |

## Run it

The script needs NumPy and the same `digits.csv.gz` file as the [Chapter 14 experiment](../README.md#the-handwriting-exercise). It checks the file’s hash. On four CPU cores it takes about 40 seconds.

```sh
python labs/comparison/compare.py /path/to/digits.csv.gz --json results.json
```

## What stayed fixed

The split has 1,200 training images and 597 test images, and it is the one used in Chapter 14. Every model trains for 3,000 Adam steps. Each step draws 128 fresh pairs with different digits and uses both orders. The learning rate starts at 0.003 and falls to zero along a cosine. We fixed these settings before the first run and did not tune them. All models and starts share the same 5,000 test pairs.

For the four networks with a linear limit, the script also removes the even part of each trained network. It asserts that the loss on the test pairs does not rise.

## Limits

This is one small dataset. The pairs reuse 597 test images, so they are not 5,000 independent examples. The split does not separate writers. The proof covers one hidden layer without biases or gates, trained or tested on both orders of every pair. It says nothing about deeper networks.

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No images are redistributed here.
