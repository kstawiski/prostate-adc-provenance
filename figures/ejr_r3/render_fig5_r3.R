#!/usr/bin/env Rscript

# Figure 5 (r3, 2026-10-23): panel b shows both arms on the same valid-original-map pairs (external review item 6).
# Figure 5: Multi-model whole-gland, zonal and candidate-lesion reanalysis
# Panel A: Between-series agreement (different-source ICC(A,1)) across absolute level summaries
#          versus within-gland dispersion and self-normalised intra-prostatic zone contrasts.
# Panel B: Discrimination of pathological extraprostatic extension (pEPE) across whole-gland,
#          zonal and candidate-lesion indices (re-executed all evaluable and original valid-map pairs).

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(ragg)
  library(systemfonts)
  library(svglite)
  library(scales)
})

if (!("Open Sans" %in% unique(systemfonts::system_fonts()$family))) {
  stop("Rendering requires Open Sans with no fallback")
}

font_family <- "Open Sans"
base_size <- 8
final_width_mm <- 170
final_height_mm <- 195
final_raster_dpi <- 600

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
root <- normalizePath(file.path(dirname(script), "..", ".."))

stab_path <- file.path(root, "analysis/work-weakness_20260926/corrected_20260930/b17_stability_summary.tsv")
disc_path <- file.path(root, "analysis/work-weakness_20260926/corrected_20260930/b17_discrimination_summary.tsv")

stab <- read.delim(stab_path, sep = "\t", stringsAsFactors = FALSE)
disc <- read.delim(disc_path, sep = "\t", stringsAsFactors = FALSE)

theme_ms5 <- theme_minimal(base_size = base_size, base_family = font_family) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    plot.title.position = "plot",
    plot.title = element_text(size = base_size + 1, face = "bold", hjust = 0),
    plot.subtitle = element_text(size = base_size - 0.5, colour = "#444444"),
    axis.title = element_text(size = base_size),
    axis.text.y = element_text(size = base_size - 0.3, colour = "#222222"),
    axis.text.x = element_text(size = base_size - 0.3),
    legend.position = "bottom",
    legend.text = element_text(size = base_size - 0.5),
    legend.title = element_blank(),
    legend.key.height = unit(3, "mm"),
    plot.margin = margin(3, 6, 4, 4)
  )

# --- Panel A: Different-source ICC(A,1) ---
stab_Order <- c(
  "lesion_cand_median_dyn_orig_ms3",
  "ts_median",
  "zonal_cg_median",
  "lesion_cand_median",
  "bamf_p40",
  "zonal_pz_median",
  "ts_p40",
  "lesion_cand_median_dyn",
  "monai_p40",
  "zonal_pz_p10",
  "ratio_pz_p10_over_cg_med",
  "ratio_pz_p40_over_cg_med",
  "ratio_pz_med_over_cg_med",
  "diff_cg_med_minus_pz_med",
  "zonal_pz_iqr",
  "monai_mad"
)

stab_labels <- c(
  lesion_cand_median_dyn_orig_ms3 = "PI-CAI lesion median (dynamic, uncoded)",
  ts_median = "TotalSegmentator WG median",
  zonal_cg_median = "MONAI CG median",
  lesion_cand_median = "PI-CAI lesion median (fixed mask)",
  bamf_p40 = "BAMF WG p40",
  zonal_pz_median = "MONAI PZ median",
  ts_p40 = "TotalSegmentator WG p40 (primary)",
  lesion_cand_median_dyn = "PI-CAI lesion median (dynamic, coded)",
  monai_p40 = "MONAI WG p40",
  zonal_pz_p10 = "MONAI PZ 10th percentile (p10)",
  ratio_pz_p10_over_cg_med = "MONAI PZ p10 / CG median (log ICC)",
  ratio_pz_p40_over_cg_med = "MONAI PZ p40 / CG median (log ICC)",
  ratio_pz_med_over_cg_med = "MONAI PZ / CG median (log ICC)",
  diff_cg_med_minus_pz_med = "MONAI CG minus PZ median",
  zonal_pz_iqr = "MONAI PZ interquartile range",
  monai_mad = "MONAI WG median absolute deviation"
)

stab_type <- c(
  lesion_cand_median_dyn_orig_ms3 = "Absolute ADC level summary",
  ts_median = "Absolute ADC level summary",
  zonal_cg_median = "Absolute ADC level summary",
  lesion_cand_median = "Absolute ADC level summary",
  bamf_p40 = "Absolute ADC level summary",
  zonal_pz_median = "Absolute ADC level summary",
  ts_p40 = "Absolute ADC level summary",
  lesion_cand_median_dyn = "Absolute ADC level summary",
  monai_p40 = "Absolute ADC level summary",
  zonal_pz_p10 = "Absolute ADC level summary",
  ratio_pz_p10_over_cg_med = "Dispersion or self-normalised zone contrast",
  ratio_pz_p40_over_cg_med = "Dispersion or self-normalised zone contrast",
  ratio_pz_med_over_cg_med = "Dispersion or self-normalised zone contrast",
  diff_cg_med_minus_pz_med = "Dispersion or self-normalised zone contrast",
  zonal_pz_iqr = "Dispersion or self-normalised zone contrast",
  monai_mad = "Dispersion or self-normalised zone contrast"
)

sa <- stab[match(stab_Order, stab$feature), ]
stopifnot(!any(is.na(sa$feature)))
sa$label <- factor(stab_labels[sa$feature], levels = stab_labels[stab_Order])
sa$group <- factor(stab_type[sa$feature],
                   levels = c("Absolute ADC level summary", "Dispersion or self-normalised zone contrast"))

panel_a <- ggplot(sa, aes(x = icc_a1_different_source, y = label, colour = group, shape = group)) +
  geom_vline(xintercept = c(0, 0.5, 0.75), linetype = c("solid", "dashed", "dotted"),
             colour = c("#BBBBBB", "#999999", "#999999"), linewidth = 0.3) +
  geom_errorbar(aes(xmin = icc_a1_different_source_ci_low, xmax = icc_a1_different_source_ci_high),
                orientation = "y", width = 0.24, linewidth = 0.42, alpha = 0.8) +
  geom_point(size = 1.9) +
  scale_colour_manual(values = c("#D55E00", "#0072B2")) +
  scale_shape_manual(values = c(16, 17)) +
  scale_x_continuous(limits = c(-0.55, 1.02), breaks = c(-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0)) +
  labs(
    title = "a  Between-series agreement (different-source pairs)",
    subtitle = "ICC(A,1) and 95% bootstrap CI across different source series\n(n = 18 TotalSegmentator and MONAI, n = 13 BAMF, n = 12 PI-CAI).",
    x = "Different-source ICC(A,1)",
    y = NULL
  ) +
  theme_ms5 +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel B: pEPE discrimination (re-executed vs original) ---
disc_Order <- c(
  "zonal_cg_median",
  "ts_median",
  "ts_p40",
  "monai_p40",
  "bamf_p40",
  "lesion_cand_median",
  "lesion_cand_median_dyn",
  "zonal_pz_median",
  "ratio_pz_med_over_cg_med",
  "diff_cg_med_minus_pz_med",
  "zonal_pz_p40",
  "zonal_pz_p10",
  "ratio_pz_p40_over_cg_med",
  "ratio_pz_p10_over_cg_med"
)

disc_labels <- c(
  zonal_cg_median = "MONAI CG median (n = 73)",
  ts_median = "TotalSegmentator WG median (n = 76)",
  ts_p40 = "TotalSegmentator WG p40 (n = 76)",
  monai_p40 = "MONAI WG p40 (n = 73)",
  bamf_p40 = "BAMF WG p40 (n = 62)",
  lesion_cand_median = "PI-CAI lesion median, fixed (n = 54)",
  lesion_cand_median_dyn = "PI-CAI lesion median, dynamic (n = 54)",
  zonal_pz_median = "MONAI PZ median (n = 73)",
  ratio_pz_med_over_cg_med = "MONAI PZ / CG median (n = 73)",
  diff_cg_med_minus_pz_med = "MONAI CG minus PZ median (n = 73)",
  zonal_pz_p40 = "MONAI PZ p40 (n = 73)",
  zonal_pz_p10 = "MONAI PZ p10 (n = 73)",
  ratio_pz_p40_over_cg_med = "MONAI PZ p40 / CG median (n = 73)",
  ratio_pz_p10_over_cg_med = "MONAI PZ p10 / CG median (n = 73)"
)

db <- disc[match(disc_Order, disc$feature), ]
stopifnot(!any(is.na(db$feature)))

parse_ci_low <- function(x) as.numeric(sub("-.*$", "", x))
parse_ci_high <- function(x) as.numeric(sub("^.*-", "", x))

db_long <- rbind(
  data.frame(
    feature = db$feature,
    label = factor(disc_labels[db$feature], levels = disc_labels[disc_Order]),
    arm = "Re-executed",
    auc = db$auc_reexecuted_valid_pairs,
    ci_low = parse_ci_low(db$auc_reexecuted_valid_pairs_ci),
    ci_high = parse_ci_high(db$auc_reexecuted_valid_pairs_ci)
  ),
  data.frame(
    feature = db$feature,
    label = factor(disc_labels[db$feature], levels = disc_labels[disc_Order]),
    arm = "Original",
    auc = db$auc_historical_valid_pairs,
    ci_low = parse_ci_low(db$auc_historical_valid_pairs_ci),
    ci_high = parse_ci_high(db$auc_historical_valid_pairs_ci)
  )
)
stopifnot(!any(is.na(db_long$auc)), !any(is.na(db_long$ci_low)))
db_long$arm <- factor(db_long$arm, levels = c("Re-executed", "Original"))

panel_b <- ggplot(db_long, aes(x = auc, y = label, colour = arm, shape = arm)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", colour = "#999999", linewidth = 0.35) +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high),
                orientation = "y", position = position_dodge(width = 0.55), width = 0.25, linewidth = 0.4, alpha = 0.8) +
  geom_point(position = position_dodge(width = 0.55), size = 1.75) +
  scale_colour_manual(values = c("#0072B2", "#666666")) +
  scale_shape_manual(values = c(16, 1)) +
  scale_x_continuous(limits = c(0.34, 0.88), breaks = c(0.4, 0.5, 0.6, 0.7, 0.8)) +
  labs(
    title = "b  Pathological EPE discrimination by zone and lesion",
    subtitle = "AUC and 95% bootstrap CI for both arms in the same examinations with valid original maps\n(n in brackets).",
    x = "Area under the ROC curve (AUC) for pEPE",
    y = NULL
  ) +
  theme_ms5 +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

figure <- panel_a / panel_b

out_dir <- file.path(root, "figures/ejr_r3")
ragg::agg_png(file.path(out_dir, "figure5.png"), width = final_width_mm, height = final_height_mm,
              units = "mm", res = final_raster_dpi, background = "white")
print(figure)
invisible(dev.off())

svglite::svglite(file.path(out_dir, "figure5.svg"),
                 width = final_width_mm / 25.4, height = final_height_mm / 25.4)
print(figure)
invisible(dev.off())

cairo_pdf(file.path(out_dir, "figure5.pdf"),
          width = final_width_mm / 25.4, height = final_height_mm / 25.4)
print(figure)
invisible(dev.off())

cat("Wrote figure5.{png,svg,pdf}\n")
