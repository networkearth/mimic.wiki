# The Motivation for `mimic`

> TL;DR - `mimic` is a toolset to make iterative development of discrete choice, probabilistic behavioral models quick and efficient.

`mimic` arose from a desire to model fish movement from pop up satellite tagging data<sup>[1](https://link.springer.com/article/10.1007/s10641-021-01083-x),[2](https://link.springer.com/article/10.1007/s10641-019-00889-0)</sup>. Amongst other things, these tags give us a likely trajectory through space for each fish for the duration of the tag's life. Something like the following:

<img width="500" alt="runs" src="https://github.com/user-attachments/assets/5b392a5d-1874-4282-be2e-f1ef6a6f4cce" />

where each color is a different fish. So how to build a model of such movement? Well, animal movement can be modeled as a discrete Markov process by discretizing the environment into a grid. At each time step, the movement can be represented as a decision, $d_i$, among a set of possible choices, $c_{i,j}$, where each choice corresponds to a grid cell the animal might reasonably move to given its current location. Then, with information about these choices, $\vec{v}\_{i}$, the model would predict the conditional probability $P(c_{i,j} | \vec{v}_{i})$ - the likelihood of the animal moving to a specific grid cell in the next time step.

This approach differs from the more common practice of predicting specific movement parameters<sup>[3](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0235750)</sup>, such as step lengths and turning angles, by instead focusing on probabilities across discrete options. This provides a key advantage because models predicting specific movements require high precision to avoid compounding errors during simulation whereas probability-based models allow for broader applications by tracking how an individual's probability mass spreads across potential trajectories over time. This flexibility enables model developers to deliver meaningful results early on, using available data, while continuing to refine and improve predictions as more information becomes available.

This process of progressive development is further strengthened by leveraging models as tools for exploratory data analysis (EDA). Because the model is probabilistic, it assigns a likelihood to each choice and trajectory and therefore can highlight specific decisions, individuals, locations, or time periods where the predicted likelihoods are unusually low compared to the rest of the data. These act as exemplars for further study. Additionally, as new models are developed, comparing likelihoods across versions can reveal what each model captures — or fails to capture — about the system. This makes the modeling process not only predictive but also a dynamic tool for uncovering patterns, refining hypotheses, and identifying areas that warrant deeper investigation.

It's also worth pointing out how broadly applicable this framing is. While our motivating example focused on one species - Chinook salmon - and one aspect of behavior - movement - this methodology is equally applicable to any problem that can be framed in terms of discreet decisions $d_i$ and choices $c_{i,j}$. This could include movements of other species such as birds or mammals and other behaviors such as food selection, mating choices, or timing of spawning. By adapting the feature set and decision structure to the system of interest, researchers can reuse the same tools to study a wide variety of different behaviors. 

However, all of this is only feasible if the process of building and refining models - beyond the initial feature engineering - is quick and efficient. Iterative modeling and EDA become impractical if each iteration demands significant time and effort.

And that, is where `mimic` comes in. `mimic` is a toolset to make iterative development of discrete choice, probabilistic behavioral models quick and efficient. 

# What Goes In and What Comes Out

> TL;DR - `mimic` takes training behavioral spaces and produces mimics and then uses those mimics to produce probabilities over inferential behavioral spaces. 

First, some terminology to make our lives easier. 

Discreet choice, probabilistic behavioral model is a mouthful so from now on we'll just refer to such a model as a "mimic". From here on out, when we you see the word mimic with no text formatting that's referring to a model whereas `mimic` with formatting refers to the tool/codebase. 

Now mimics are built like any other model - with data. However, for mimics that data comes in a very specific form - as a series of decisions $d_i$ with a set of possible choices $c_{i,j}$ (of which one was selected) and a set of feature vectors $\vec{v}\_{i,j}$ describing each of these choices. This means that we can format our entire training dataset like this:

| _decision | _choice | feature1 | feature2 | ... | featureN | _selected |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 |  4.0 | "blue" | ... | 0.14 | False |
| 0 | 0 |  4.2 | "green" | ... | 0.98 | True |
| ... | ... | ... | ... | ... | ... | ... |
| M | 1 |  9.1 | "yellow" | ... | -0.24 | False |

If, on the other hand, we were trying to use our mimic to make inferences about behavior, we'd end up with a very similar looking table:

| _decision | _choice | feature1 | feature2 | ... | featureN | probability |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 |  4.0 | "blue" | ... | 0.14 | 0.1 |
| 0 | 0 |  4.2 | "green" | ... | 0.98 | 0.9 |
| ... | ... | ... | ... | ... | ... | ... |
| M | 1 |  9.1 | "yellow" | ... | -0.24 | 0.25 |

Where nothing is different from the training dataset besides the replacement of the "_selected" column for a "probability" column. Given the other columns are shared, we give them a name - a behavioral space - as they describe the space of behaviors over which we will either be training or inferencing. 

Alright with those two definitions out of the way we can be very concise about what goes into `mimic` and what comes out:

`mimic` takes training behavioral spaces and produces mimics and then uses those mimics to produce probabilities over inferential behavioral spaces. 

# What Next?

Check out the [guide](https://github.com/networkearth/mimic/wiki/How-to-Build-and-Use-a-Mimic) on using `mimic` to build mimics!
