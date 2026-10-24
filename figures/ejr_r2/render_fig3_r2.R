#!/usr/bin/env Rscript

# Examination-level agreement between original and re-executed p40 (revision 2, 2026-09-30). Re-executed values use
# the coded DICOM real-world value mapping where present (scale rule in Supplementary Methods S2).
#
# Panel A shows every paired observation rather than group percentages, so a
# reader can see that the unchanged-workflow pairs are flat lines and that the
# workflow-discordant pairs move in both directions.
# Panel B is the difference-versus-mean view of the same 82 pairs.
# Panel C separates, for the 18 different-source pairs, the part of the paired
# difference attributable to changed voxel values from the part attributable to
# re-selection of the largest connected low-ADC region.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(ragg)
  library(systemfonts)
  library(svglite)
  library(scales)
  library(jsonlite)
})

if (!("Open Sans" %in% unique(systemfonts::system_fonts()$family))) {
  stop("Rendering requires Open Sans with no fallback")
}

font_family <- "Open Sans"
base_size <- 8
final_width_mm <- 170
final_height_mm <- 150
final_raster_dpi <- 600

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
root <- normalizePath(file.path(dirname(script), "..", ".."))

data_path <- file.path(root, "figures/ejr_r2/figure3_data_corrected.tsv")
d <- read.delim(data_path, sep = "\t", stringsAsFactors = FALSE)
stopifnot(nrow(d) == 82L)

state_levels <- c(
  "Unchanged source and processing",
  "Different source series",
  "Value and source record disagree"
)
state_labels <- c(
  "Unchanged source and processing (n = 58)",
  "Different source series (n = 18)",
  "Value and source record disagree (n = 6)"
)
legend_labels <- state_labels
d$workflow_state <- factor(d$workflow_state, levels = state_levels, labels = state_labels)
palette <- setNames(c("#0072B2", "#D55E00", "#CC79A7"), state_labels)
shapes <- setNames(c(16, 17, 15), state_labels)

theme_ms5 <- theme_minimal(base_size = base_size, base_family = font_family) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    plot.title = element_text(size = base_size + 1, face = "bold", hjust = 0),
    plot.subtitle = element_text(size = base_size - 0.5, colour = "#444444"),
    strip.text = element_text(size = base_size - 0.5, face = "plain"),
    axis.title = element_text(size = base_size),
    legend.position = "none",
    plot.margin = margin(2, 4, 2, 2)
  )

# Panel A: every paired observation.
long <- rbind(
  data.frame(case_token = d$case_token, workflow_state = d$workflow_state,
             arm = "Original", value = d$historical_p40, changed = d$changed),
  data.frame(case_token = d$case_token, workflow_state = d$workflow_state,
             arm = "Re-executed", value = d$reexecuted_p40, changed = d$changed)
)
long$arm <- factor(long$arm, levels = c("Original", "Re-executed"))

panel_a <- ggplot(long, aes(x = arm, y = value, group = case_token)) +
  geom_line(aes(colour = workflow_state, alpha = ifelse(changed == 1, "changed", "unchanged")),
            linewidth = 0.35) +
  geom_point(aes(colour = workflow_state, shape = workflow_state,
                 alpha = ifelse(changed == 1, "changed", "unchanged")), size = 0.8) +
  facet_wrap(~workflow_state, nrow = 1, labeller = label_wrap_gen(width = 24)) +
  scale_colour_manual(values = palette) +
  scale_shape_manual(values = shapes) +
  scale_alpha_manual(values = c(changed = 0.95, unchanged = 0.35), guide = "none") +
  scale_y_continuous(limits = c(650, 1560), breaks = c(750, 1000, 1250, 1500)) +
  labs(
    title = "a  Paired p40 values, every examination",
    subtitle = "Each line is one examination. Flat lines are unchanged pairs.",
    x = NULL, y = "p40 (µm²/s)"
  ) +
  theme_ms5

# Panel B: difference versus mean.
panel_b <- ggplot(d, aes(x = mean_p40, y = difference)) +
  geom_hline(yintercept = 0, colour = "#999999", linewidth = 0.3) +
  geom_point(aes(colour = workflow_state, shape = workflow_state), size = 1.3, alpha = 0.9) +
  scale_colour_manual(values = palette, name = NULL) +
  scale_shape_manual(values = shapes, name = NULL) +
  scale_y_continuous(limits = c(-450, 480), breaks = c(-400, -200, 0, 200, 400)) +
  labs(
    title = "b  Difference versus mean",
    subtitle = "Re-executed minus original, all 82 paired\nexaminations.",
    x = "Mean of the paired values (µm²/s)",
    y = "Difference (µm²/s)"
  ) +
  theme_ms5 +
  theme(legend.position = "bottom",
        legend.text = element_text(size = base_size - 1.5),
        legend.key.height = unit(3, "mm"),
        legend.margin = margin(0, 0, 0, 0)) +
  guides(colour = guide_legend(ncol = 1), shape = guide_legend(ncol = 1))

# Panel C: what drove the difference in the different-source pairs.
ch <- d[!is.na(suppressWarnings(as.numeric(d$value_component))), ]
ch$value_component <- as.numeric(ch$value_component)
ch$region_component <- as.numeric(ch$region_component)
ch <- ch[order(abs(ch$difference)), ]
ch$rank <- seq_len(nrow(ch))
comp <- rbind(
  data.frame(rank = ch$rank, component = "Changed voxel values\n(region held fixed)", value = ch$value_component),
  data.frame(rank = ch$rank, component = "Re-selection of the\nmeasurement region", value = ch$region_component)
)
comp$component <- factor(comp$component,
  levels = c("Changed voxel values\n(region held fixed)", "Re-selection of the\nmeasurement region"))

panel_c <- ggplot(comp, aes(x = rank, y = value)) +
  geom_hline(yintercept = 0, colour = "#999999", linewidth = 0.3) +
  geom_segment(data = ch, aes(x = rank, xend = rank, y = 0, yend = difference),
               inherit.aes = FALSE, colour = "#CCCCCC", linewidth = 1.6) +
  geom_point(aes(colour = component, shape = component), size = 1.2) +
  scale_colour_manual(values = c("#000000", "#E69F00"), name = NULL) +
  scale_shape_manual(values = c(16, 18), name = NULL) +
  scale_y_continuous(trans = scales::pseudo_log_trans(sigma = 20, base = 10),
                     breaks = c(-300, -100, 0, 100, 300)) +
  labs(
    title = "c  Original-region-first allocation",
    subtitle = "18 different-source pairs. Grey bar is the total difference.\nThe split depends on order (Supplementary Table S8).",
    x = "Examinations, ordered by absolute paired difference",
    y = "Contribution (µm²/s, symmetric log scale)"
  ) +
  theme_ms5 +
  theme(legend.position = "bottom",
        legend.text = element_text(size = base_size - 1.5),
        legend.key.height = unit(3, "mm"),
        axis.text.x = element_blank())

figure <- panel_a / (panel_b | panel_c) +
  plot_layout(heights = c(0.92, 1.08))

out_png <- file.path(root, "figures/ejr_r2/figure3.png")
dir.create(file.path(root, "figures/vector"), showWarnings = FALSE, recursive = TRUE)
ragg::agg_png(out_png, width = final_width_mm, height = final_height_mm,
              units = "mm", res = final_raster_dpi, background = "white")
print(figure)
invisible(dev.off())

svglite::svglite(file.path(root, "figures/ejr_r2/figure3.svg"),
                 width = final_width_mm / 25.4, height = final_height_mm / 25.4)
print(figure)
invisible(dev.off())

cairo_pdf(file.path(root, "figures/ejr_r2/figure3.pdf"),
    width = final_width_mm / 25.4, height = final_height_mm / 25.4)
print(figure)
invisible(dev.off())

cat("wrote", out_png, "\n")
