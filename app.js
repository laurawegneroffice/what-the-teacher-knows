const alphaCopy = {
  "0": "Labels-only control: the probe-derived soft-target term is removed. This isolates what ModernBERT learns directly from the recorded ICD-10 labels.",
  "0.7": "Primary student: 70% weight on probe-derived soft targets and 30% on recorded labels.",
  "1": "Probe-only control: the recorded-label term is removed. The student learns only from probabilities produced by the label-supervised probes."
}

document.querySelectorAll("[data-alpha]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("[data-alpha]").forEach((b) => b.classList.remove("active"))
    button.classList.add("active")
    document.getElementById("alphaExplain").textContent = alphaCopy[button.dataset.alpha]
  })
})

const placement = {
  before: {
    headline: "Only the decision threshold changes. The probe probabilities remain fixed.",
    body: "This can reduce a measured group gap without improving the underlying probability estimates. Across the 16 configurations, the median F1 of the least reliably coded group fell in 14.",
    marker: 18,
    positive: false
  },
  during: {
    headline: "The hard training target changes, so the student can learn different probabilities.",
    body: "Fairness-adjusted probe decisions replace the recorded hard targets during training. The median F1 of the least reliably coded group increased in 13 of 16 configurations relative to the matched control.",
    marker: 80,
    positive: true
  },
  after: {
    headline: "The trained student remains fixed. Only group-specific decision thresholds change.",
    body: "This is a pure post-processing intervention. The median F1 of the least reliably coded group fell in all 16 configurations relative to the primary student.",
    marker: 8,
    positive: false
  }
}

document.querySelectorAll("[data-placement]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("[data-placement]").forEach((b) => b.classList.remove("active"))
    button.classList.add("active")
    const item = placement[button.dataset.placement]
    document.getElementById("placementHeadline").textContent = item.headline
    document.getElementById("placementBody").textContent = item.body
    const marker = document.getElementById("directionMarker")
    marker.style.left = `${item.marker}%`
    marker.classList.toggle("positive", item.positive)
  })
})

const revealTargets = document.querySelectorAll(".section-heading, .claim, .future-grid article, .methods-list article")
revealTargets.forEach((el) => el.classList.add("reveal"))

if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible")
        observer.unobserve(entry.target)
      }
    })
  }, { threshold: 0.12 })
  revealTargets.forEach((el) => observer.observe(el))
} else {
  revealTargets.forEach((el) => el.classList.add("visible"))
}