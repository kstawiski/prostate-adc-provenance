#!/usr/bin/env Rscript

# Graphical abstract for the European Journal of Radiology submission, revision 2 (2026-09-30). Re-executed values use
# the coded DICOM real-world value mapping where present.
# Journal rule (Guide for Authors, 29.09.2026): at least 531 x 1328 pixels (h x w), readable at 5 x 13 cm.
# The canvas is built at the exact print size (130 x 52 mm) with the house base size of 8 pt, so nothing is
# shrunk after rendering. Left: every paired p40 value by workflow state, from the same data as Figure 3a.
# Right: the counts and the cohort discrimination, as reported in the Results. No journal branding.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(ragg)
  library(systemfonts)
  library(svglite)
  library(jsonlite)
})

if (!("Open Sans" %in% unique(systemfonts::system_fonts()$family))) stop("Rendering requires Open Sans")
font_family <- "Open Sans"
base_size <- 8
width_mm <- 130
height_mm <- 52

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
root <- normalizePath(file.path(dirname(script), "..", ".."))
d <- read.delim(file.path(root, "figures/ejr_r2/figure3_data_corrected.tsv"), stringsAsFactors = FALSE)
stopifnot(nrow(d) == 82L)

state_levels <- c("Unchanged source and processing", "Different source series", "Value and source record disagree")
changed <- tapply(d$changed, d$workflow_state, sum)[state_levels]
n <- table(d$workflow_state)[state_levels]
stopifnot(all(changed == c(0, 18, 5)), all(n == c(58, 18, 6)))
state_labels <- sprintf(c("Unchanged\n%d/%d changed", "Different source\n%d/%d changed", "Records disagree\n%d/%d changed"),
                        as.integer(changed), as.integer(n))
d$state <- factor(d$workflow_state, levels = state_levels, labels = state_labels)
palette <- setNames(c("#0072B2", "#D55E00", "#CC79A7"), state_labels)

long <- rbind(
  data.frame(case_token = d$case_token, state = d$state, arm = "Original", value = d$historical_p40, changed = d$changed),
  data.frame(case_token = d$case_token, state = d$state, arm = "Re-executed", value = d$reexecuted_p40, changed = d$changed)
)
long$arm <- factor(long$arm, levels = c("Original", "Re-executed"))

left <- ggplot(long, aes(x = arm, y = value, group = case_token, colour = state)) +
  geom_line(aes(alpha = ifelse(changed == 1, "c", "u")), linewidth = 0.35) +
  geom_point(aes(alpha = ifelse(changed == 1, "c", "u")), size = 0.6) +
  facet_wrap(~state, nrow = 1) +
  scale_colour_manual(values = palette, guide = "none") +
  scale_alpha_manual(values = c(c = 0.95, u = 0.35), guide = "none") +
  scale_y_continuous(limits = c(650, 1560), breaks = c(750, 1000, 1250, 1500)) +
  scale_x_discrete(labels = c("Original", "Re-run")) +
  labs(x = NULL, y = "p40 (\u00b5m\u00b2/s)") +
  theme_minimal(base_size = base_size, base_family = font_family) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        plot.title = element_text(size = base_size, face = "bold"),
        strip.text = element_text(size = base_size - 1),
        axis.text = element_text(size = base_size - 1.5),
        axis.title.y = element_text(size = base_size - 1),
        plot.margin = margin(2, 3, 2, 2))

msgs <- list(
  list("p40 (<40th-pct region median) changed only with source/processing differences", "bold"),
  list("Dispersion raw ICC 0.89\u20130.91 and PZ/CG log ICC 0.71\u20130.83 exceeded raw levels", "plain"),
  list("Exploratory PZ p10 raised pEPE (extraprostatic extension) AUC 0.571 to 0.681", "plain"),
  list("Conflicting scaling tags shifted medians 2.5\u20133.8-fold (p10 4.4-fold). Check each exam.", "bold")
)
line_h <- 0.056  # 7 pt text at 0.95 line height is about 2.8 mm on a 52 mm canvas; the text column spans the full height
y <- 0.97
rows <- list()
for (m in msgs) {
  wrapped <- paste(strwrap(m[[1]], width = 36), collapse = "\n")
  n_lines <- length(strsplit(wrapped, "\n")[[1]])
  rows[[length(rows) + 1]] <- data.frame(y = y, label = wrapped, face = m[[2]])
  last_lines <- n_lines
  y <- y - n_lines * line_h - 0.06
}
msg <- do.call(rbind, rows)
stopifnot(min(msg$y) - last_lines * line_h > 0.02)
right <- ggplot(msg) +
  geom_text(aes(x = 0, y = y, label = label, fontface = face), hjust = 0, vjust = 1, size = (base_size - 1) / .pt,
            family = font_family, lineheight = 0.95, colour = "#222222") +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
  theme_void(base_family = font_family) +
  theme(plot.margin = margin(4, 2, 2, 5))

figure <- (left + wrap_elements(full = right) + plot_layout(widths = c(1.3, 1))) +
  plot_annotation(title = "Stored prostate ADC values re-measured in 82 examinations",
                  theme = theme(plot.title = element_text(size = base_size, face = "bold", family = font_family)))

out <- file.path(root, "figures/ejr_r2")
ragg::agg_png(file.path(out, "graphical_abstract.png"), width = width_mm, height = height_mm, units = "mm", res = 600, background = "white")
print(figure); invisible(dev.off())
ragg::agg_tiff(file.path(out, "graphical_abstract.tif"), width = width_mm, height = height_mm, units = "mm", res = 600,
               background = "white", compression = "lzw")
print(figure); invisible(dev.off())
svglite::svglite(file.path(out, "graphical_abstract.svg"), width = width_mm / 25.4, height = height_mm / 25.4)
print(figure); invisible(dev.off())
cairo_pdf(file.path(out, "graphical_abstract.pdf"), width = width_mm / 25.4, height = height_mm / 25.4)
print(figure); invisible(dev.off())
cat("wrote graphical abstract\n")
