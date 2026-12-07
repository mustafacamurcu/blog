---
layout: page
title: About
permalink: /about/
hide_title: true
---

<div class="about-intro" markdown="1">
<img class="about-photo" src="{{ '/assets/img/profile.jpg' | relative_url }}" alt="Mustafa Camurcu" width="160" height="160">

<div markdown="1">
I'm Mustafa Camurcu, a software engineer working on GPU performance and LLM inference. This blog is where I write up that work: profiling slow kernels, working out why they're slow, and measuring what a fix gains in real workloads.

I also tinker with real-time graphics and simulations.

[Resume (PDF)]({{ '/assets/Mustafa_Camurcu_Resume.pdf' | relative_url }}) · [GitHub](https://github.com/mustafacamurcu) · [LinkedIn](https://www.linkedin.com/in/mustafacamurcu/)
</div>
</div>

<h2 class="about-recent">Recent posts</h2>

{% include post-cards.html limit=3 %}
