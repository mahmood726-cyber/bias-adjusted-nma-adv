# B4 reference values for multi-arm random effects and the design shift.
#
# Usage:  Rscript tests/r_reference/b4_reference.R tests/r_reference/b4_reference.json
#
# The model fitted here is the one the package claims to fit, written independently:
#   * contrasts against the first arm (by arm id) of each study, with the shared-arm
#     sampling covariance (Var = v_b + v_k, Cov = v_b);
#   * random effects Var(d_ik) = tau2, Cov(d_ik, d_il) = tau2/2 within a study
#     (metafor rma.mv, struct = "CS" with rho fixed at 1/2), REML;
#   * the design shift oriented by treatment, not by arm label: in each study the
#     lowest-sorted treatment carries no shift and every other arm carries it, so a
#     contrast plus-minus gets  1[plus != control] - 1[minus != control].
# Because the model is written on the treatment scale, every value below is invariant
# to arm labels; the Python tests fit both the original and the reversed arm labels
# against the same numbers. netmeta is a second, independent reference for the core
# random-effects NMA (REML and DL).
suppressPackageStartupMessages({
  library(metafor)
  library(netmeta)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "b4_reference.json"

# ---- continuous network: 7 studies, two 3-arm studies, two non-randomised ----
arms <- data.frame(
  study     = c("S1","S1","S1","S2","S2","S3","S3","S4","S4","S5","S5","S6","S6","S7","S7","S7"),
  design    = c("rct","rct","rct","rct","rct","rct","rct","rct","rct","nrs","nrs","nrs","nrs","rct","rct","rct"),
  arm_id    = c("a1","a2","a3","a1","a2","a1","a2","a1","a2","a1","a2","a1","a2","a1","a2","a3"),
  treatment = c("A","B","C","A","B","A","C","B","C","A","B","A","C","A","B","C"),
  mean      = c(1.0,1.6,2.3,1.1,1.3,0.9,1.2,1.5,2.4,1.0,2.0,0.8,1.9,1.2,1.5,2.5),
  se        = 0.1,
  n         = 100,
  stringsAsFactors = FALSE
)

build_contrasts <- function(arms, value, variance) {
  rows <- list(); vblocks <- list()
  for (s in unique(arms$study)) {
    a <- arms[arms$study == s, ]
    a <- a[order(a$arm_id), ]
    b <- a[1, ]; nb <- a[-1, , drop = FALSE]
    control <- min(a$treatment)
    k <- nrow(nb)
    V <- matrix(variance(b), k, k)
    diag(V) <- variance(b) + sapply(seq_len(k), function(i) variance(nb[i, ]))
    vblocks[[s]] <- V
    for (i in seq_len(k)) {
      rows[[length(rows) + 1]] <- data.frame(
        study = s, design = b$design, plus = nb$treatment[i], minus = b$treatment,
        yi = value(nb[i, ]) - value(b),
        z = as.numeric(nb$treatment[i] != control) - as.numeric(b$treatment != control),
        stringsAsFactors = FALSE)
    }
  }
  d <- do.call(rbind, rows)
  d$comp <- paste(d$plus, d$minus, sep = "-")
  for (t in setdiff(sort(unique(c(d$plus, d$minus))), "A")) {
    d[[paste0("d", t)]] <- as.numeric(d$plus == t) - as.numeric(d$minus == t)
  }
  list(d = d, V = bldiag(vblocks))
}

cc <- build_contrasts(arms, function(r) r$mean, function(r) r$se^2)
d <- cc$d; V <- cc$V

coef_out <- function(fit, names_map) {
  est <- coef(fit); se <- sqrt(diag(vcov(fit)))
  list(
    effects = as.list(setNames(unname(est[names(names_map)]), unname(names_map))),
    ses     = as.list(setNames(unname(se[names(names_map)]), unname(names_map)))
  )
}
trt_map <- c(dB = "B", dC = "C")

# core random-effects NMA, REML, tau2/2 off-diagonal
core_reml <- rma.mv(yi, V, mods = ~ dB + dC - 1, random = ~ comp | study,
                    struct = "CS", rho = 0.5, method = "REML", data = d)
core <- coef_out(core_reml, trt_map)
core$tau <- sqrt(core_reml$tau2)

# netmeta as an independent check of the core model
p <- pairwise(treat = treatment, mean = mean, sd = se * sqrt(n), n = n,
              studlab = study, data = arms, sm = "MD")
nm_out <- function(method) {
  nm <- netmeta(p, reference.group = "A", common = FALSE, random = TRUE,
                method.tau = method)
  list(
    effects = list(B = nm$TE.random["B", "A"], C = nm$TE.random["C", "A"]),
    ses     = list(B = nm$seTE.random["B", "A"], C = nm$seTE.random["C", "A"]),
    tau     = nm$tau
  )
}

# bias model: treatment effects + one design shift (nrs vs rct), flat prior on the shift
bias_fe_fit <- rma.mv(yi, V, mods = ~ dB + dC + I(z * (design == "nrs")) - 1,
                      data = d, method = "FE")
bias_fe <- coef_out(bias_fe_fit, c(trt_map))
bias_fe$shift_nrs <- unname(coef(bias_fe_fit)[3])
bias_fe$shift_nrs_se <- unname(sqrt(diag(vcov(bias_fe_fit)))[3])

bias_re_fit <- rma.mv(yi, V, mods = ~ dB + dC + I(z * (design == "nrs")) - 1,
                      random = ~ comp | study, struct = "CS", rho = 0.5,
                      method = "REML", data = d)
bias_re <- coef_out(bias_re_fit, c(trt_map))
bias_re$shift_nrs <- unname(coef(bias_re_fit)[3])
bias_re$shift_nrs_se <- unname(sqrt(diag(vcov(bias_re_fit)))[3])
bias_re$tau <- sqrt(bias_re_fit$tau2)

# ---- survival network (piecewise exponential, one interval) ----
# log hazard = log((events + cc) / person_time), variance = 1 / (events + cc), cc = 0.5,
# exactly as nma_pool's SurvivalNPHPooler builds its arm-level inputs (default cc).
surv <- data.frame(
  study     = c("S1","S1","S1","S2","S2","S3","S3","S5","S5","S5","S4","S4"),
  treatment = c("A","B","C","A","B","A","C","A","B","C","B","C"),
  events    = c(40,20,15,20,33,45,12,30,31,40,12,30),
  pt        = c(400,400,400,380,390,420,410,400,400,400,300,310),
  stringsAsFactors = FALSE
)
surv$design <- "rct"
surv$arm_id <- paste0("a", surv$treatment)
cc_s <- 0.5
sc <- build_contrasts(surv, function(r) log((r$events + cc_s) / r$pt),
                      function(r) 1 / (r$events + cc_s))
surv_fit <- rma.mv(yi, sc$V, mods = ~ dB + dC - 1, random = ~ comp | study,
                   struct = "CS", rho = 0.5, method = "REML", data = sc$d)
survival <- coef_out(surv_fit, trt_map)
survival$tau <- sqrt(surv_fit$tau2)

out <- list(
  generated_by = "tests/r_reference/b4_reference.R",
  versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                  metafor = as.character(packageVersion("metafor")),
                  netmeta = as.character(packageVersion("netmeta")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  continuous_arms = arms,
  survival_arms = surv[, c("study", "treatment", "events", "pt")],
  core_reml_metafor = core,
  core_reml_netmeta = nm_out("REML"),
  core_dl_netmeta = nm_out("DL"),
  bias_fe_flat_metafor = bias_fe,
  bias_re_reml_metafor = bias_re,
  survival_reml_metafor = survival
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), out_path)
cat("wrote", out_path, "\n")
