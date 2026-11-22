# Cassette

This repo contains the code for a reverse-mode automatic differentiation engine in C++, and uses it to answer one question - How much does the way a computation is recorded affect the cost of computing gradients for a statistical model?

## Background
Automatic differentiation \(autodiff\) is essentially a method to compute derivatives by repeatedly applying the chain rule to elementary operations, proposed by R. E. Wengert in 1964. This method avoids many problems that arise from other differentiation methods such as round-off errors in numerical differentiation and exponential expression swell in symbolic differentiation (Baydin et al, 2018). Hence, autodiff is commonly used in neural networks to compute the gradient of the loss function. 

The general idea behind autodiff is to decompose complex functions into elementary operations \(addition, multiplication, exponents, and trigonometry\) with known derivatives. This allows us to propogate the derivatives of each decomposed section into a single derivative of the overall function. 

There are two ways to evaluate the derivatives - forward mode and reverse mode. The key difference between forward mode and reverse mode is that forward mode can only compute the derivative with respect to one parameter at a time, so with $n$ parameters, you'd need $n$ passes. Whereas with reverse mode, you just need one backward pass to compute all $n$ derivatives. Especially in neural networks with billions of parameters, forward mode lacks the scalability in order to perform efficiently. The details of forward mode will not be discussed further as we will be focusing on reverse mode autodiff. 

As for reverse mode, given $f: \mathbb{R}^n \rightarrow \mathbb{R}^m$, we define adjoints $\bar{v}_i$ as the partial derivative of an output $y_j$ w.r.t. an intermediate value $v_i$. Then, in a forward pass, we apply elementary operations to calculate the final output and at each intermediate operation and value, we store it. This allows us to perform a reverse pass, in which we start from the output variable and compute each adjoint using the intermediate values and derivatives of the intermediate operations we stored.

## Two designs
The two most common designs for a reverse mode autodiff engine is either a tape or a computation graph. Both are built from the forward pass to store the intermediate components and differ in the execution of the reverse pass.

The computation graph design builds a directed acyclic graph (DAG) where the nodes are the intermediate components and the elementary options that built it, and the edges are the previous components used to build this node. Before running the reverse pass, we have to perform a topological sort to ensure that the nodes that 'consume' the current node has been processed completely. Then we run depth-first search from the output node, compute the adjoints, and arrive at the gradients of the input nodes. Autodiff engines like Andrej Karpathy's micrograd implement this design. 

The tape design, also known as a Wengert list, sequentially builds a list of the intermediate components and during the reverse mode, we simply traverse the list in reverse to compute the adjoints. Autodiff engines like TensorFlow's gradientTape implement this design. 

## Research question
How do the recording design and reuse of the recording affect, separately and together, the time and memory needed to compute the gradient of a statistical model's log-posterior, and how does that effect change with model size?

## Hypotheses
First we define the metric we use as the speed-up of design B over design A, calculated using the ratio of median times: 
$$S_{B/A} = \frac{\hat{M}_A}{\hat{M}_B}$$
so $S > 1$ means design B is faster. 

| | Hypothesis | 
| --- | --- |
|H1 (representation)| The tape is faster than the graph of objects, both when rebuilt on every call and when reused: S(tape/graph) > 1 in both settings.| 
| H2 (reuse) | Reusing a recording is faster than rebuilding it, for both representations: S(reuse/rebuild) > 1 for the graph and for the tape. |
| H3 (interaction) | Reuse saves more time for the graph than for the tape, because recording a graph (one heap allocation per node) costs more than recording a tape. |
| H4 (size) | When the model is written with vector operations, the speedups shrink as model size grows, because arithmetic grows with size while the number of recorded operations does not. | 
| H5 (control) | When the same model is written with scalar operations only, the speedups stay roughly constant across sizes, because the number of recorded operations grows in step with the arithmetic. |

## Results


## Requirements and how to reproduce


## Project structure 


## Limitations


## Extensions


## Sources
[what is automatic differentiation](https://huggingface.co/blog/andmholm/what-is-automatic-differentiation)  
[Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767)  
[A simple automatic derivative evaluation program](https://dl.acm.org/doi/10.1145/355586.364791)