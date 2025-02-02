# Quick Start Guide

A mimic is built by:

1. Building a training [behavioral space](https://github.com/networkearth/mimic/wiki/Overview#what-goes-in-and-what-comes-out) with an `_individual` column designating who the choices came from and a `_train` column indicating whether the data should be used for training or testing. 
2. [`mimic log-odds build-contrast`](https://github.com/networkearth/mimic/wiki/API-Documentation#4-building-contrasts) - Running [contrast sampling](https://github.com/networkearth/mimic/wiki/How-to-Build-a-Mimic#contrast-sampling) to prepare the data for [log-odds modeling](https://github.com/networkearth/mimic/wiki/How-to-Build-a-Mimic#contrast-sampling)
3. [`mimic log-odds build-dataset`](https://github.com/networkearth/mimic/wiki/API-Documentation#1-building-training-sets) - Converting the data into log-odds tensorflow format. 
4. [`mimic log-odds run-experiment`](https://github.com/networkearth/mimic/wiki/API-Documentation#2-building-models) - Train mimics (models) over a hyper parameter search. 

A mimic is used by:

1. Building a [behavioral space](https://github.com/networkearth/mimic/wiki/Overview#what-goes-in-and-what-comes-out). 
2. [`mimic log-odds run-batch-infer`](https://github.com/networkearth/mimic/wiki/API-Documentation#3-making-inferences) - Use your model to run inferences!

# Theory

## Background

Standard probabilistic deep learning networks are typically framed as a classification problem, using categorical cross-entropy as the loss function<sup>[1](https://www.manning.com/books/probabilistic-deep-learning)</sup>. Using such a loss function amounts to minimizing the negative log likelihood across the examples in the training data. Each output neuron represents a potential choice, with the model predicting the probability of each choice being correct based on this loss formulation. For these choices, we provide the network with features encapsulating the relevant information. Training is then comprised of providing a series such decisions. 

However, this formulation introduces a critical challenge: if there are $N$ features per choice and $M$ potential choices, the overall dimensionality of the input space becomes $N \cdot M$. Adding even a single feature increases the dimensionality by $M$ not just 1.

This growth poses a significant challenge due to the "curse of dimensionality", where the amount of data required to effectively train models can grow exponentially with the dimensionality of the input space<sup>[2](https://link.springer.com/chapter/10.1007/11494669_93)</sup>.

## Log-Odds Modeling

To address this issue we could take advantage of the order invariance of choices in the traditional framing. In other words the order in which choices are presented to the model should not matter. For instance, whether a particular choice appears in the first or the thirteenth position should have no impact on the model's operation. This property allows for data augmentation by reordering choices. In essence, for each training example, $M!$ (factorial of the number of choices) augmented examples can be created.

The issue with this approach is that as your augmented data size grows to match the needs of the greater dimensionality, so too does the time required for training. So while the problem remains theoretically possible, the potential exponential uptick in time complexity poses a significant practical issue.

![log_odds](https://github.com/user-attachments/assets/5709079e-bc17-4cdd-830e-e43ac981c3fc)

Instead we propose an adjustment to the standard framing of probabilistic machine learning. Instead of predicting the probabilities directly, we predict the log-odds $\phi_m$ for each choice and calculate the probability $p_m$ using the softmax function:

$$p_m = \frac{e^{\phi_m}}{\sum_{m=1}^{M}e^{\phi_m}}$$

This approach reduces the feature space dimensionality to $N$ and effectively increases the number of training examples by a factor of $M$.

We can implement this log-odds model using standard probabilistic deep learning techniques by replicating the "log-odds model" weights across all $M$ choices. The outputs are fed into a softmax layer with $M$ units, where the layer's weights are set to the identity matrix and biases are set to zero. Using categorical cross-entropy as the loss function ensures compatibility with standard probabilistic deep learning while enabling us to train the log-odds weights and significantly reduce the problem's dimensionality.

## Contrast Sampling

A practical issue with our log-odds framing is that as $M$ grows large most instances of the internal log-odds model would ideally report very low log-odds, resulting in low probabilities. Ideally, only one choice should produce $p_m=1$. This is analogous to a class imbalance problem, where the model becomes prone to predicting the most common class.

To address this, we balance the training data. Instead of presenting the model with full decisions containing all $M$ choices, we create training pairs, or contrasts, where each pair consists of one selected choice and one unselected choice. This approach is valid because the log-odds model focuses on the relative likelihood of choices, making the number of choices considered at any one time irrelevant.

The primary risk in using contrasts is introducing bias by disproportionately sampling certain combinations of choices. To mitigate this, we randomly sample pairs from each decision, ensure an equal number of contrasts per decision, and an equal number of decisions per individual. This preserves the balance across the training data and avoids skewing the model's learning.

## Taking Advantage of the Cloud

Finally, in deep learning the specific layer sizes, depth, optimizer, learning rate, and other parameters best suited to a particular problem are not usually known from the start. Therefore it is important to do hyperparameter tuning in order to discover the best parameters for a particular problem. Practically this means training large numbers of models - a process that is usually very compute intensive. Even with just 3 parameters 5 distinct values each results in 125 distinct models. Furthermore as with any search over a non-convex space, the initial seed can have impacts on the final solution. Therefore, training deep learning models requires training many models per problem.

This challenge can be overcome by virtue of the fact that these models can all be trained independently and therefore in parallel. This is a perfect use case for cloud compute where one can spin up, for a short time and a reasonable cost, a large number of machines and do all of the hyperparameter tuning in parallel.

## Summary

In summary the steps in applying log-odds modeling are:

- Discretize the behaviors into distinct decisions $d_i$ and choices $c_{i,j}$. 
- Resample the choices using contrast sampling
- Apply log-odds modeling to the contrasts, taking advantage of cloud compute to efficiently search the hyperparameter space
- Use the trained model to make inferences on the original decisions (as opposed to the contrasts)

# Practical Tips

## Building the Behavioral Space

When starting one of these problems, you'll typically have access only to the specific decisions made by individuals in the training data. To train a model, you’ll need to reconstruct the decision space—identifying all available choices at each step and joining relevant features. The same process is required at inference time, making it crucial to retain and reuse the code used to build the training behavioral space.

Constructing these spaces can be highly data-intensive. For example, a fish movement model may require integrating tens of gigabytes of environmental data. To handle this efficiently, a scalable database like Athena is strongly recommended.

To streamline your workflow, it's best practice to create a `behavioral_space` folder in each `mimic` project to store the SQL used for building behavioral spaces.

## Splitting the Data

As with any machine learning project, you’ll need to separate your data into training, validation, and test sets. However, a key consideration is that much of your data may come from the same individuals, introducing high correlation. To prevent your model from “cheating,” it’s best to split by individual—assigning some to training, validation, and test sets separately whenever possible.

## Organizing Your `mimic` Workflow
One of the core principles of mimic is iterative development—building multiple models with different features, hyperparameters, and configurations. However, without a clear organization system, this can quickly become unmanageable. Here are some best practices to keep your work structured and reproducible.

**Versioning Strategy**

We recommend a three-tier versioning system:

`<features_id>.<contrasts_id>.<model_id>`

1. Features ID (`features_id`): Increment this whenever you add new features, change normalization, or modify your train/validation split.
2. Contrasts ID (`contrasts_id`): Change this when adjusting contrast sampling parameters.
3. Model ID (`model_id`): Use this to track different feature subsets used in training.

For inferences, we suggest maintaining separate tables for:

- Inferences over contrasts
- Inferences over full behavioral spaces

**Saving Configs & Code**

To maintain clarity and reproducibility, we recommend structuring your project with dedicated folders for each key step, storing relevant SQL and JSON files:

- `behavioral_spaces/` – SQL defining feature tables
- `contrasts/` – SQL defining contrast sets
- `datasets/` – Processed training/validation/test data
- `models/` – Model configurations and checkpoints
- `inferences/` – Inference results and scripts

By following this structure, you can easily track iterations, reproduce results, and avoid organizational chaos.

## EDA and Debugging

One of the key strengths of `mimic` is its ability to facilitate exploratory data analysis (EDA) through probabilistic modeling. Unlike deterministic models that require highly predictive features to be useful, mimic models assign probabilities to each decision, allowing for early insights even when predictive power is limited. This makes it possible to extract meaningful patterns from behavioral data while iteratively refining models.

A major advantage of this approach is that the model itself highlights patterns and gaps in the data. By comparing likelihoods across different individuals, locations, or time periods, users can pinpoint unexpected behaviors, low-confidence predictions, and areas where additional features may improve accuracy. For example, in movement modeling, `mimic` can reveal migration tendencies, deviations from expected paths, or correlations with environmental factors.

But enough talk, a picture is worth a thousand words! We'll show two examples of how this can be put in practice from the problem that spawned `mimic`. 

![ll_change_train](https://github.com/user-attachments/assets/b57a6301-c5bc-4c25-a7ca-65fe2552b088)

Here we have three plots, one each for a different movement mimic. To build these models we discretized space into Uber h3 cells (resolution 4) and allowed the fish to pick from any h3 cell within 100km. This usually resulted in 19 choices. So without any information at all we'd have a 1/19 chance of predicting the right movement. We then built three different models, each with a little bit more information. The first only had information on how far the fish would go, the second included information on direction, and the third information on food sources as well (mixed layer thickness and net primary productivity for those interested). What each of the plots show us is how the average log likelihood changed, per individual, with each update to the model (over the individuals in the training data). Positive numbers are good, negative numbers are bad. The colors represent the areas in which the fish were caught.

Right away we can see that distance is super helpful to all of the regions, direction was very helpful to the yellow and dark blue regions, and food was especially helpful in the areas where direction was a bit of a wash. Lots of helpful insight and direction with very little effort (all we did was run `mimic log-odds run-batch-infer` three times and then run a query over Athena). 

Here's the same for our validation set:

![ll_change_val](https://github.com/user-attachments/assets/9245c39f-29b9-41df-90cb-93580f60b492)

We can break this down even further and look at specific decisions from individuals who either performed really well or really poorly.

![hd_positive](https://github.com/user-attachments/assets/9145fcc2-1343-4741-86c1-3bfc3eac583a)

For example here are three fish from our validation set that performed quite well when we added the direction information. These plots show the movement decisions as arrows where the color indicates the change in log likelihood for that specific decision in moving from one model to the other. Here blue is good and red is bad. 

Compare this to a set of fish that did quite poorly when we added the direction feature:

![hd_negative](https://github.com/user-attachments/assets/02e3754a-87d0-43c1-a0b4-3f39b2cbb716)

and a clear pattern emerges - our direction feature allowed our model to figure out that these fish (in aggregate) have a tendency to move south east when they decide to really go for it. And once again getting this data was really simple. 

All in all this example shows that by using this modeling process and looking at the likelihood changes per individual, decision, or group of choices, the modeling can be used to identify classes of behaviors that warrant additional investigation as well as identify general tendencies in the data. You can use the model to help build the model. 

