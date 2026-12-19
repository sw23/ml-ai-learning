<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg">
    <img alt="ML / AI Learning Path" src=".github/assets/logo-light.svg" width="656">
  </picture>
</h1>

<p align="center">Capturing interesting articles, videos, papers, and projects. Enjoy!</p>

## 2026

### Mar 4: VS-Code built-in browser agent tool 🛠
- Tested the built-in browser agent tool in VS Code [Browser Agent Testing Guide](https://code.visualstudio.com/docs/copilot/guides/browser-agent-testing-guide).
- Enabled rapid testing of [fp-conv](https://sw23.github.io/fp-conv/) UI and function.

### Mar 1: Copilot instruction, agent, prompt, and skill instructions 📄
- The following GitHub Copilot instruction files have been helpful for generating new instructions, agents, prompts, and skills:
  - [Copilot Instructions](https://github.com/github/awesome-copilot/blob/main/instructions/instructions.instructions.md)
  - [Copilot Agents](https://github.com/github/awesome-copilot/blob/main/instructions/agents.instructions.md)
  - [Copilot Prompts](https://github.com/github/awesome-copilot/blob/main/instructions/prompt.instructions.md)
  - [Copilot Skills](https://github.com/github/awesome-copilot/blob/main/instructions/agent-skills.instructions.md)
- Github Copilot can fetch these directly using `fetch_tool` calls in the prompt.

### Feb 16: Automating Android app testing with Mobile-MCP 🛠
- Used [Mobile-MCP](https://github.com/mobile-next/mobile-mcp) to automate testing of Android User Interface on the emulator.
- GitHub Copilot Agents able to use MCP server and adb commands to visually test app changes.

### Feb 14: Added support for WebMCP to fp-conv tool 🛠
- Added Javascript API calls for [proposed WebMCP protocol](https://github.com/webmachinelearning/webmcp/blob/main/docs/proposal.md) to [fp-conv](https://github.com/sw23/fp-conv/pull/18).
- WebMCP allows AI Agents to leverage web-based tools and APIs in a browser.

## Jan 26: Deep Dive into Maia 200 Architecture 📺
- [Blog post](https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/) and [video](https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/) detailing the architecture of the Azure Maia 200 AI accelerator chip.
- [Tech Blog post](https://techcommunity.microsoft.com/blog/azureinfrastructureblog/deep-dive-into-the-maia-200-architecture/4489312) contains a closer look at the design, including details about the enhanced Tensor Core.
- "An integrated reshaper up‑converts low‑precision formats at line rate prior to computation, ensuring seamless dataflow without introducing bottlenecks."

## Jan 24: Testing Google Antigravity for web development 🛠
- Used [Google Antigravity](https://antigravity.google/) to inspect and clean-up visual aspects of the [fp-conv](https://sw23.github.io/fp-conv/) tool in the browser.
- Ability to control the browser is promising but I ended up completing the task in VS Code with GitHub Copilot (using manually captured screenshots).

## 2025

### Dec 5-12: Google DeepMind - Vibe Code with Gemini 3 Pro in AI Studio 🛠
- Participated in the [Kaggle DeepMind Hackathon](https://www.kaggle.com/competitions/gemini-3), 1 of 4099 projects submitted.
- Used [Google Gemini 3 Pro](https://gemini.google/) in [Google AI Studio](https://ai.google.dev/studio) to create cooking science simulator.

### Nov 21: Learn the basics of Google Antigravity 📺
- Overview of Google Antigravity, featuring AI control of the browser, artifacts, and agent orchestration.
- Author: [Google Antigravity](https://www.youtube.com/@googleantigravity) on [YouTube](https://www.youtube.com/watch?v=nTOVIGsqCuY)

### Nov 21: Creating images with Gemini 3 + Nano Banana
- Experimented with [Google Gemini 3](https://gemini.google/) with Nano Banana to create website favicons.
- Images generated with 'Thinking with 3 Pro' followed the prompt better than those generated with 'Fast' mode.

### Nov 17: Inside Maia 100 📺
- [Slides](https://hc2024.hotchips.org/assets/program/conference/day2/81_HC2024.Microsoft.Xu.Ramakrishnan.final.v2.pdf) and [video](https://www.youtube.com/watch?v=kCXcZf4glcM&t=1917s) detailing the architecture of the Azure Maia 100 AI accelerator chip

### Nov 6: Bing Image Generator 🖼
- Experimented with [Bing Image Generator](https://www.bing.com/images/create) to create images using DALLE-3 and MAI-Image-1.
- DALLE-3 images looked more like drawings or digital design, while MAI-Image-1 looked more like Microsoft Clip Art.
- MAI-Image-1 was better at following complex prompts.

### Nov 4: Microsoft Certified: Azure AI Fundamentals certification 📜
- Completed the [AI-900: Microsoft Certified: Azure AI Fundamentals](https://learn.microsoft.com/en-us/credentials/certifications/azure-ai-fundamentals/?practice-assessment-type=certification) certification exam.
- Topics included AI/ML concepts and model types, responsible AI, and Azure AI/ML services.

### Oct 20: Paper: Video Models Are Zero Shot Learners and Reasoners 📄
- [Paper](https://arxiv.org/abs/2509.20328) Shows that video models can perform some zero-shot learning and reasoning tasks already, and may be on track towards general-purpose visual understanding.

### Oct 12: Trending AI Papers on Hugging Face 📄
- A collection of trending AI papers curated by Hugging Face and upvoted by the community.
- [Hugging Face Daily Papers](https://huggingface.co/papers/month/2025-10)

### Oct 4: Paper: Crossing the Reward Bridge 📄
 - [Paper](https://arxiv.org/abs/2503.23829) Proposes extending reinforcement learning with verifiable rewards (RLVR) to domains that don't have well-defined boolean reward functions.

### Sep 24: Paper: ChipNeMo: Domain-Adapted LLMs for Chip Design 📄
- [Paper](https://arxiv.org/abs/2311.00176) ChipNeMo implements domain adaptation techniques to adapt LLMs to chip design (domain-adaptive tokenization, domain adaptive pretraining, retrieval-augmented generation, etc.).

### Sep 15-19: Hackathon Project: Training SLMs with ART (Agent Reinforcement Trainer) 🛠
- Part of a project team training SLMs using [ART (Agent Reinforcement Trainer)](https://github.com/OpenPipe/ART)
- Relevant Links:
  [Kaggle: CUREBench Competition](https://www.kaggle.com/competitions/cure-bench),
  [ToolUniverse: Scientific Model Context Protocol](https://github.com/mims-harvard/ToolUniverse)
  [CURE-Bench Starter Kit](https://github.com/mims-harvard/CUREBench)
  [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent)
  [TxAgent-T1 Model](https://huggingface.co/mims-harvard/TxAgent-T1-Llama-3.1-8B)
  [Qwen3 Models](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)


### Sep 7: Paper: Retention is All You Need 📄
- [Paper](https://arxiv.org/abs/2304.03103) Applies several ML models to predict employee attrition. Interesting insights and presents a good approach that could be leveraged in other domains

### Aug 24: Paper: LoRA: Low-Rank Adaptation of Large Language Models 📄
- [Paper](https://arxiv.org/abs/2106.09685) Efficient fine-tuning of large language models using low-rank adaptation (LoRA)

### Aug 23: Paper: Learning to summarize from human feedback 📄
- [Paper](https://arxiv.org/abs/2009.01325) Using human feedback and reinforcement learning to improve model performance

### Aug 23: Paper: Improving Language Understanding by Generative Pre-Training 📄
- [Paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) Paper introducing GPT (Generative Pre-Training Transformer)

### Aug 23: Paper: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding 📄
- [Paper](https://arxiv.org/abs/1810.04805) Paper introducing BERT (Bidirectional Encoder Representations from Transformers)

### Aug 18: Visualizing Transformers and Attention 📺
- Visualization of multi-headed attention and transformer computations
- Author [Grant Sanderson](https://www.youtube.com/@GrantSanderson) on [YouTube](https://www.youtube.com/watch?v=KJtZARuO3JY)

### Aug 10: Paper: Mixture of Recusions 📄
- [Paper](https://arxiv.org/abs/2507.10524) Proposes a new architecture to reduce training and deployment costs of LLMs

### Jul 27: Paper: Small Language Models are The Future of Agentic AI 📄
- [Paper](https://arxiv.org/abs/2506.02153) arguing that small language models (SLMs) are more efficient for agentic AI than large language models (LLMs)

### Jul 25: Setup and Tested Claude Code 🛠
- Set up [Claude Code](https://claude.ai/code) to analyze and [refactor code](https://github.com/sw23/life-model/pull/91)
- Useful Links:
  [Claude Code Setup](https://docs.anthropic.com/en/docs/claude-code/setup#install-and-authenticate),
  [GitHub CLI](https://github.com/cli/cli),

### Jul 23: Useful VS Code + GitHub Copilot Resources 📚
- [GitHub Copilot in VS Code cheat sheet](https://code.visualstudio.com/docs/copilot/reference/copilot-vscode-features)
- [Awesome GitHub Copilot Customizations](https://github.com/github/awesome-copilot)

### Jul 22: Paper: Chain of Thought Monitorability 📄
- [Paper](https://arxiv.org/abs/2507.11473) advocating for keeping chain of thought (CoT) in LLMs to improve interpretability and safety

### Jul 20: Paper: Attention Is All You Need 📄
- [Paper](https://arxiv.org/abs/1706.03762) introducing the Transformer architecture, an improvement over RNNs and CNNs

### Jul 19: Paper: A Configurable Cloud-Scale DNN Processor for Real-Time AI 📄
- [Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/06/ISCA18-Brainwave-CameraReady.pdf) detailing Microsoft's BrainWave Neural Processing Unit (NPU) architecture

### Jul 17: Hardware for ML and ML for Hardware Lecture 📺
- Benefits of "tensor slices" (matrix mult blocks) in FPGAs to accelerate ML workloads
- PPA tradeoffs of [Compute-RAMs](https://en.wikipedia.org/wiki/Computational_RAM) in FPGAs
- Presenter: [Lizy K. John](https://www.ece.utexas.edu/people/faculty/lizy-john) on [YouTube](https://www.youtube.com/watch?v=wxcPbn9C42A)

### Jul 14: Created MCP Server for Hardware Design tools
- Used [Python-SDK (FastMCP)](https://github.com/modelcontextprotocol/python-sdk) to create a Model Context Protocol (MCP) server for hardware design tools
- [Model Context Protocol Documentation](https://modelcontextprotocol.io/introduction)

### Jul 2: Open-sourcing circuit tracing tools 📄
- Open source tool to visualize the circuits of Large Language Models
- Author: [Anthropic](https://www.anthropic.com/) on [Anthropic Research](https://www.anthropic.com/research/open-source-circuit-tracing)
- [Neuronpedia](https://www.neuronpedia.org/gemma-2-2b/graph), [GitHub Repository](https://github.com/safety-research/circuit-tracer)

### Jul 2: MCP vs API: Simplifying AI Agent Integration with External Data 📺
- Brief overview of MCP (Model Context Protocol)
- Author: [IBM Technology](https://www.youtube.com/@IBMTechnology) on [YouTube](https://www.youtube.com/watch?v=7j1t3UZA1TY)

### Jun 28: Google Gemini CLI 🛠
- Google Gemini CLI is a command line interface providing features similar to GitHub Copilot (but via the terminal)
- Tested on removing a warning displayed in unit tests; not successful but the interface shows promise
- [GitHub Repository](https://github.com/google-gemini/gemini-cli)

### Jun 26: Deep Learning: Getting Started 📚
- High-level overview of Deep Learning concepts
- Instructor: Kumaran Ponnambalam on [LinkedIn Learning](https://www.linkedin.com/learning/deep-learning-getting-started) (1hr 13m course)

### Jun 26: Reinforcement Learning Foundations 📚
- A brief intro to Reinforcement Learning
- Instructor: Khaulat Abdulhakeem on [LinkedIn Learning](https://www.linkedin.com/learning/reinforcement-learning-foundations) (44m course)

### Jun 7: Assigning GitHub Copilot Work Items 🛠️
- GitHub Copilot can be assigned tasks and will open Pull Requests
  ([source](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/assigning-issues-and-pull-requests-to-other-github-users))
- [Pull Request: Add button to toggle display of collected coins](https://github.com/sw23/coin-collection-android-US/pull/2)

### Jun 2: Advanced Python Projects: Build AI Applications 📚
- Walks through using Python to build AI applications (1h 47m course)
- Packages:
  [textblob](https://textblob.readthedocs.io/en/dev/),
  [fastapi](https://pypi.org/project/fastapi/),
  [langchain](https://pypi.org/project/langchain/),
  [streamlit](https://pypi.org/project/streamlit/)
- Instructor: Priya Mohan on [LinkedIn Learning](https://www.linkedin.com/learning/advanced-python-projects-build-ai-applications) ([GitHub](https://github.com/LinkedInLearning/advanced-python-projects-build-ai-applications-4465602-1))

### May 24: Google Jules Asynchronous Coding Agent 🛠️
- Google Jules can create Pull Requests for GitHub Open Source projects
  ([source](https://blog.google/technology/google-labs/jules/))
- [Pull request: Automated CI/CD for App Store Deployments with GitHub Releases](https://github.com/anwilli5/coin-collection-android-US/pull/267)
  - Note: Code had several problems and needed to be reworked

### May 24: The Most Useful Thing AI Has Ever Done 📺
- How Google DeepMind's [AlphaFold](https://deepmind.google/science/alphafold/) advanced protein folding research
- Author: [Veritasium](https://www.youtube.com/@veritasium) on [YouTube](https://youtu.be/P_fHJIYENdI?si=lRzITfLKfUpST_a0)

### Apr 22: But what is a neural network? 📺
- An overview and visualization of how neural networks work
- Author: [3Blue1Brown](https://www.youtube.com/@3blue1brown) on [YouTube](https://youtu.be/aircAruvnKk?si=XS0veh6P1cFF2AMQ)

### Apr 21: What's next for AI at DeepMind, Google's artificial intelligence lab 📺
- Interview with Demis Hassabis, CEO of Google DeepMind, about the future of AI
- Author: [60 Minutes](https://www.youtube.com/@60minutes) on [YouTube](https://youtu.be/1XF-NG_35NE?si=v89S2FJADINIAACy)

### Apr 26: NotebookLM Antique Radio Project 🛠️
- Uploaded the schematics, specs, and YouTube videos to [NotebookLM](https://notebooklm.ai/) to create an antique radio knowledge base
- Used NotebookLM to developed a detailed repair guide for the antique vacuum tube radio

### Mar 22: AI Learns Insane Monopoly Strategies 📺
- AI applied to Monopoly and the strategies it learns
- Author: [b2studios](https://www.youtube.com/@b2stud) on [YouTube](https://www.youtube.com/watch?v=dkvFcYBznPI)

## 2024

### Dec 25: NotebookLM WWII Document Project 🛠️
- Used [Azure AI Document Intelligence](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/model-overview) to convert old type-written WWII documents into searchable text
- Uploaded the documents to [NotebookLM](https://notebooklm.ai/) to create a knowledge base
- Used the podcast feature to generate a podcast about the documents

### Apr 3: Azure Maia for the era of AI: From silicon to software to systems 📄
- Article introducing the Azure Maia 100 AI accelerator chip ([source](https://azure.microsoft.com/en-us/blog/azure-maia-for-the-era-of-ai-from-silicon-to-software-to-systems/))

### Mar 23: How AI Discovered a Faster Matrix Multiplication Algorithm 📺
- How Google DeepMind used AlphaTensor to discover a new matrix multiplication algorithm
- Author: [Quanta Magazine](https://www.youtube.com/@QuantaScienceChannel) on [YouTube](https://www.youtube.com/watch?si=CF3R044DAXl4tNA8&v=fDAPJ7rvcUw)

## 2023

### Dec 4: What runs ChatGPT? Inside Microsoft's AI supercomputer 📺
- High level overview of Microsoft's AI supercomputer effort
- Author [Microsoft Mechanic](https://www.youtube.com/@MSFTMechanics) on [YouTube](https://www.youtube.com/watch?v=Rk3nTUfRZmo)

### Nov 4: Training AI to Play Pokemon with Reinforcement Learning 📺
- Using Reinforcement Learning to train an AI to play Pokemon
- Author: [Peter Whidden](https://www.youtube.com/@peterwhidden) on [Youtube](https://youtu.be/DcYLT37ImBY?si=_quFPszyRGC4FGxt)

### Aug 13: How Amazon Is Making Custom Chips To Catch Up In Generative A.I. Race 📺
- Overview of Amazon's custom chip efforts for AI, including the Trainium and Inferentia chips
- Author: [CNBC](https://www.youtube.com/@CNBC) on [YouTube](https://youtu.be/rViVFrQg4Hk?si=WwWUhO-pZY40zpPm)

### May 29: How Nvidia Grew From Gaming To A.I. Giant, Now Powering ChatGPT 📺
- Recent history of Nvidia's growth and its role in AI, including the A100 chip
- Author [CNBC](https://www.youtube.com/@CNBC) on [YouTube](https://www.youtube.com/watch?v=d3L2uPuxOxU)

### May 13: FP8 Training @NeurIPS 2018 (NIPS2018) 🔬
- Training neural networks with 8-bit floating point numbers ([paper](https://arxiv.org/abs/1812.08011))
- Author [CNBC](https://www.youtube.com/@CNBC) on [YouTube](https://youtu.be/sTN6luW8wHo?si=IJPJ-VF4epWKMZQK)

### Mar 13: Generative AI: Working with Large Language Models 📚
- Brief overview of Large Language Models and early models
- Instructor: Jonathan Fernandes on [LinkedIn Learning](https://www.linkedin.com/learning/generative-ai-working-with-large-language-models) (1h 22m course)
- Topics Covered:
  [Large Language Models](https://en.wikipedia.org/wiki/Large_language_model),
  [Generative AI](https://en.wikipedia.org/wiki/Generative_artificial_intelligence),
  [Transformers](https://en.wikipedia.org/wiki/Transformer_(machine_learning_model)),
  [Attention](https://en.wikipedia.org/wiki/Attention_(machine_learning))

### Feb 16: AI Pair Programming with GitHub Copilot 📚
- Basic introduction to using GitHub Copilot
- Instructor: Ronnie Sheer on [LinkedIn Learning](https://www.linkedin.com/learning/ai-pair-programming-with-github-copilot) (1h 17m course)
- Topics Covered:
  [GitHub Copilot](https://en.wikipedia.org/wiki/GitHub_Copilot)

## 2022

### Aug 25: Principal Component Analysis (PCA), Step-by-Step 📺
- A step-by-step guide to Principal Component Analysis
- Author: [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) on [YouTube](https://youtu.be/FgakZw6K1QQ?si=e7rX4rMkGWnYw763)

### Aug 25: K-means clustering 📺
- Explanation of K-means clustering
- Author [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) on [YouTube](https://youtu.be/4b5d3muPQmA?si=dd7eD37zU0zHTBLN)

## 2021

### Oct 12-16: Hackathon Project 🛠️
- Used Machine Learning to recommend unit tests to run based on code changes

### Sep 13-17: ML and AI for Software Developers (5 day course) 📚
- Instructor: Jeff Prosise at [Wintellect](https://www.wintellect.com/course/ml-and-ai-for-software-developers/) ([GitHub](https://github.com/jeffprosise/Deep-Learning))
- Topics Covered:
  [k-means Clustering](https://en.wikipedia.org/wiki/K-means_clustering),
  [k-nearest Neighbors](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm),
  [Random Forests](https://en.wikipedia.org/wiki/Random_forest),
  [Gradient Boosting](https://en.wikipedia.org/wiki/Gradient_boosting),
  [Support Vector Machines](https://en.wikipedia.org/wiki/Support_vector_machine),
  [Naive Bayes Classifier](https://en.wikipedia.org/wiki/Naive_Bayes_classifier),
  [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis),
  [Convolutional Neural Networks](https://en.wikipedia.org/wiki/Convolutional_neural_network)

## 2015

### Jan 12 - Mar 13: Heterogeneous Parallel Programming Course 📚
- Instructor: Wen-mei Hwu at University of Illinois at Urbana-Champaign on <strike>[Coursera](https://class.coursera.org/hetero-004/)</strike> [Archive.org](https://archive.org/details/academictorrents_8903d0871c652b96c7b29db738cea76902d65888/lectures/week1/Heterogeneous+Parallel+Programming+0.0+1.1+Course+Overview.mp4) (9 week course)
- Topics Covered:
  [Heterogeneous Computing](https://en.wikipedia.org/wiki/Heterogeneous_computing),
  [Parallel Programming](https://en.wikipedia.org/wiki/Parallel_programming),
  [Tiled Matrix Multiplication](https://en.wikipedia.org/wiki/Matrix_multiplication_algorithm#Parallel_and_distributed_algorithms),
  [CUDA](https://en.wikipedia.org/wiki/CUDA)

## 2014

### Jun 16 - Aug 22: Machine Learning Course 📚
- Instructor: Andrew Ng at Stanford on <strike>[Coursera](https://class.coursera.org/ml-006/)</strike> [Coursera](https://www.coursera.org/learn/machine-learning) (10 week course)
- Topics Covered:
  [Supervised Learning](https://en.wikipedia.org/wiki/Supervised_learning),
  [Unsupervised Learning](https://en.wikipedia.org/wiki/Unsupervised_learning),
  [Linear Regression](https://en.wikipedia.org/wiki/Linear_regression),
  [Artificial Neural Networks](https://en.wikipedia.org/wiki/Artificial_neural_network),
  [Backpropagation](https://en.wikipedia.org/wiki/Backpropagation),
  [Support Vector Machines](https://en.wikipedia.org/wiki/Support-vector_machine),
  [Kernel Methods](https://en.wikipedia.org/wiki/Kernel_method),
  [Clustering](https://en.wikipedia.org/wiki/Cluster_analysis),
  [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis),
  [Anomaly Detection](https://en.wikipedia.org/wiki/Anomaly_detection),
  [Recommender Systems](https://en.wikipedia.org/wiki/Recommender_system)








