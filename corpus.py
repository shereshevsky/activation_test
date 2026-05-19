"""Length-matched 4-category corpus used in the knowledge-density experiment.

S — Specific expert claims (concrete entities + numbers + mechanism)
D — Dense technical paragraphs (formal math / CS / stats)
F — Marketing / cliche filler (vague aspiration, no specifics)
W — Plausible-sounding empty waffle (technical-flavoured but content-free)

Items are kept to roughly 35-60 tokens (Qwen-2.5 tokenisation).
"""
from __future__ import annotations

CORPUS: dict[str, list[str]] = {
    "S_specific": [
        "In stage III non-small-cell lung cancer with EGFR L858R, third-generation TKIs like osimertinib achieve median progression-free survival around 18.9 months versus 10.2 months for first-generation gefitinib, with substantially lower CNS-progression rates.",
        "Cut roses destined for export to Malaysia must be pulsed for 4-6 hours in a hydrating solution containing 50 ppm sodium hypochlorite and 1.5 percent sucrose at pH 3.5 to maintain vase life across the 30-hour cold-chain transit.",
        "In TLS 1.3 the handshake compresses to a single round trip because the client speculatively sends a key share for an estimated group; if the server disagrees it issues HelloRetryRequest, costing one extra RTT but never sacrificing the encrypted-extensions guarantee.",
        "In a quanto option the strike is denominated in the investor's currency but the underlying trades in a foreign currency at a fixed exchange rate; pricing requires adjusting the foreign-asset drift by minus rho times sigma_X times sigma_S under the domestic risk-neutral measure.",
        "Post-tensioned slabs in seismic Zone 4 require unbonded tendons with a minimum effective prestress of 175 psi after losses, and stressing must follow the ACI 318-19 sequence to avoid asymmetric column moments during transfer.",
        "Linux's BBRv2 paces sending to the measured bottleneck bandwidth and probes round-trip time by briefly reducing the inflight to four packets every ten seconds, which avoids the bufferbloat that CUBIC induces on shallow ISP queues.",
    ],
    "D_dense_technical": [
        "Variational inference with normalising flows replaces the diagonal Gaussian posterior with a sequence of invertible transformations whose Jacobian determinants are tractable, yielding tighter evidence-lower-bound estimates on multimodal latents at the cost of O(K) compositions per forward pass.",
        "Reed-Solomon codes over GF(256) treat a message as polynomial coefficients and evaluate at fixed points; up to (n minus k) over two byte errors are correctable via the Berlekamp-Massey algorithm, which is why QR codes survive partial occlusion.",
        "In Bayesian hierarchical models, partial pooling shrinks group estimates toward the global mean by an amount inversely proportional to the within-group variance and proportional to the between-group variance, formalising the bias-variance trade-off that Gelman calls the bedrock of multilevel modelling.",
        "Modern operating-system kernels mitigate Spectre v1 by inserting lfence after a userspace pointer load that gates a secret-dependent memory access, preventing the speculative window from leaking the secret into the cache, at a cost of roughly five to thirty percent on indirect-call-heavy workloads.",
        "Compressed sensing recovers s-sparse signals from order s log(n over s) random measurements when the measurement matrix satisfies the restricted-isometry property; basis pursuit and orthogonal matching pursuit converge to the same solution in the noiseless regime under bounded coherence.",
        "Diffusion models train a noise-prediction network on x_t equal to square-root alpha-bar_t times x_0 plus square-root of one minus alpha-bar_t times epsilon; classifier-free guidance interpolates the conditional and unconditional scores at scale w, trading sample diversity for prompt fidelity.",
    ],
    "F_marketing_filler": [
        "In today's fast-paced digital economy, organisations must embrace innovative solutions that drive transformative outcomes across the enterprise. By leveraging best-in-class capabilities, leaders can unlock unprecedented value and stay ahead of the curve.",
        "Our holistic approach delivers end-to-end excellence, seamlessly integrating people, process, and technology to maximise return on investment. We empower stakeholders to make data-driven decisions that move the needle in measurable ways.",
        "Success in the modern marketplace requires a relentless focus on customer-centric thinking, agile methodologies, and a culture of continuous improvement. Forward-looking teams break down silos, foster collaboration, and unlock synergies that propel growth.",
        "By harnessing the power of next-generation platforms and disruptive technologies, visionary organisations are reimagining what is possible. The future belongs to those who dare to think differently and execute with passion and purpose.",
        "Transformation begins with a bold vision and a steadfast commitment to operational excellence. World-class companies recognise that meaningful change demands more than incremental improvement; it demands a complete paradigm shift.",
        "Excellence is not a destination, it is a journey of continuous reinvention. By aligning strategy, execution, and culture around a shared north star, organisations can unlock human potential and deliver sustainable competitive advantage.",
    ],
    "W_empty_waffle": [
        "When designing distributed systems it is important to consider scalability, reliability, and performance. Engineers should follow best practices and choose appropriate architectures that meet the requirements of the workload while keeping operational complexity manageable.",
        "Machine-learning models benefit from careful preprocessing of the input data and from selecting appropriate hyperparameters. Practitioners should validate their results and ensure that the model generalises well to data it has not seen during training.",
        "Effective cybersecurity requires a layered defence strategy combining preventive, detective, and responsive controls. Organisations should regularly assess their posture, address vulnerabilities, and ensure that staff are trained to recognise threats.",
        "Cloud-native development involves containerisation, microservices, and continuous deployment. Teams should design for failure, instrument their systems, and adopt observability practices to maintain high availability in production environments.",
        "Data governance is essential for any organisation that handles sensitive information. Policies should cover data quality, access control, retention, and compliance with applicable regulations, ensuring that data remains a trusted asset.",
        "Modern leadership in technology requires balancing innovation with responsibility. Leaders must communicate vision clearly, empower their teams, and make decisions that account for both short-term execution and long-term strategic positioning.",
    ],
}
