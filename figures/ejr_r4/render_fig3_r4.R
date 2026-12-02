#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

font_family <- "Open Sans"
if (!font_family %in% systemfonts::system_fonts()$family) {
  stop("Rendering requires Open Sans with no fallback")
}

# Rscript render_fig3_r4.R [WORK_DIR] [OUTPUT_DIR]
# WORK_DIR contains inputs/ and results/ from the agreement and origin analysis.
args <- commandArgs(trailingOnly = TRUE)
work_dir <- if (length(args) >= 1L) args[1] else "/path/to/project/analysis/agreement_and_origin"
out_dir <- if (length(args) >= 2L) args[2] else file.path(work_dir, "figures")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
figure_spec <- "render_fig3_r4.R"

sources <- c(
  pairs = "inputs/table_S6_paired_values_r2.tsv",
  categories = "inputs/pair_categories.tsv",
  agreement = "results/agreement_by_state.tsv",
  shifts = "results/category_shifts.tsv",
  attribution = "results/attribution_by_origin.tsv"
)

tables <- lapply(sources, function(path) {
  tab <- read.delim(
    file.path(work_dir, path), check.names = FALSE, colClasses = "character",
    na.strings = NULL, fileEncoding = "UTF-8"
  )
  tab$data_row <- seq_len(nrow(tab))
  tab
})

token_col <- "Examination token"
state_col <- "Workflow state"
original_col <- "p40, stored original record (µm²/s)"
reexecuted_col <- "p40 re-executed (µm²/s)"
states <- c("unchanged source and processing", "different source series",
            "value and source record disagree")
state_titles <- c("Unchanged source and processing", "Different source series",
                  "Value and source record disagree")
state_palette <- setNames(c("#0072B2", "#D55E00", "#CC79A7"), states)
state_shapes <- setNames(c(16, 17, 15), states)

pct_to_log <- function(pct) log1p(as.numeric(pct) / 100)
minus <- function(text) sub("^-", "−", text)
axis_percent <- function(pct) ifelse(pct == 0, "0", paste0(minus(sprintf("%+g", pct)), "%"))

pairs <- data.frame(
  token = tables$pairs[[token_col]],
  state = factor(tables$pairs[[state_col]], levels = states),
  original = as.numeric(tables$pairs[[original_col]]),
  reexecuted = as.numeric(tables$pairs[[reexecuted_col]]),
  data_row = tables$pairs$data_row
)
stopifnot(
  !anyDuplicated(pairs$token), !anyNA(pairs),
  all(is.finite(pairs$original) & pairs$original > 0),
  all(is.finite(pairs$reexecuted) & pairs$reexecuted > 0)
)
pairs$geom_mean <- sqrt(pairs$original * pairs$reexecuted)
pairs$log_ratio <- log(pairs$reexecuted / pairs$original)
pairs$relative_pct <- 100 * expm1(pairs$log_ratio)

state_counts <- table(pairs$state)
state_labels <- sprintf("%s (n = %d)", state_titles, state_counts)
different_source <- pairs$state == states[2]
record_disagree <- pairs$state == states[3]

# Select agreement estimates using both statistic and interval method.
agreement_keys <- data.frame(
  id = c("bias", "lower_limit", "upper_limit"),
  statistic = paste0(c("Bland-Altman bias", "lower limit of agreement",
                       "upper limit of agreement"), ", log ratio back-transformed"),
  ci_method = c("t", "Bland-Altman 1999, t", "Bland-Altman 1999, t"),
  line_name = c("Bias", "Lower limit", "Upper limit"),
  line_type = c("solid", "dashed", "dashed")
)
agreement <- merge(
  agreement_keys,
  subset(tables$agreement, feature == "p40" & group == "different_source"),
  by = c("statistic", "ci_method"), sort = FALSE
)
stopifnot(
  nrow(agreement) == nrow(agreement_keys), !anyDuplicated(agreement$id),
  all(agreement$unit == "%"), all(as.numeric(agreement$n) == sum(different_source))
)
agreement$estimate_log <- pct_to_log(agreement$estimate)
agreement$low_log <- pct_to_log(agreement$ci_low)
agreement$high_log <- pct_to_log(agreement$ci_high)
agreement$label <- sprintf(
  "%s %s%% (%s to %s)", agreement$line_name,
  minus(sprintf("%+.1f", as.numeric(agreement$estimate))),
  minus(sprintf("%.1f", as.numeric(agreement$ci_low))),
  minus(sprintf("%.1f", as.numeric(agreement$ci_high)))
)

# Join on examination token. The fourth row includes both map-origin groups.
category <- tables$categories
series_groups <- c("B", "G", "P", "L")
stopifnot(
  !anyDuplicated(category$examination_token),
  setequal(category$examination_token, pairs$token[different_source]),
  all(category$category %in% series_groups)
)
series <- pairs[different_source | record_disagree, ]
series$category_row <- match(series$token, category$examination_token)
series$group <- category$category[series$category_row]
series$group[series$state == states[3]] <- "L"
series$group <- factor(series$group, levels = series_groups)
series <- series[order(series$group, series$log_ratio, series$token), ]
series_counts <- table(series$group)
series_labels <- sprintf(
  "%s (n = %d)",
  c("Stored map included a higher b-value or\nanother diffusion acquisition",
    "Stored value from a large-field, lymph-node,\ncomposed or test series",
    "Stored value from a sagittal series",
    "Stored value from a locally fitted map"),
  series_counts
)

# Cycle through four vertical lanes in x order. Horizontal coordinates stay exact.
series$display_y <- unlist(lapply(split(series$log_ratio, series$group), function(x) {
  rep(c(-0.09, 0.20, -0.38, 0.49), length.out = length(x))
}), use.names = FALSE)
shift_y <- -0.66
shift_cap_span <- 0.20
b_ordinate_limits <- c(-0.88, 0.65)
shifts <- subset(tables$shifts, feature == "p40" & group %in% c("B", "G"))
stopifnot(
  nrow(shifts) == 2L, setequal(shifts$group, c("B", "G")),
  all(as.numeric(shifts$n) == series_counts[shifts$group])
)
shifts$group <- factor(shifts$group, levels = series_groups)
shifts$estimate_log <- pct_to_log(shifts$mean_log_ratio_pct)
shifts$low_log <- pct_to_log(shifts$mean_log_ratio_pct_ci_low)
shifts$high_log <- pct_to_log(shifts$mean_log_ratio_pct_ci_high)

# The row code is insufficient on its own for several attribution contrasts.
origin_groups <- c("Source series", "Conversion to physical units", "Segmentation, same map",
                   "Later processing, same map and mask")
origin_keys <- data.frame(
  row = c("1", "2a", "3", "4", "4", "4P", "5", "5", "5"),
  contrast = c(
    "different source series, all 18",
    "value and source record disagree (6)",
    "rescale coefficients only vs coded unit mapping (re-executed arm, all 82)",
    "p40: BAMF vs TotalSegmentator mask",
    "p40: MONAI whole gland vs TotalSegmentator mask",
    "pooled: per-examination maximum over the 10 perturbations",
    "consistent voxel gate vs primary",
    "common gate vs primary",
    "integer truncation: untruncated vs truncated p40"
  ),
  heading = rep(origin_groups, c(2, 1, 3, 3)),
  name = c(
    "Different source series",
    "Locally fitted versus vendor map,\nsame series",
    "Rescale coefficients only versus\ncoded mapping",
    "Second gland model, BAMF",
    "Third gland model, MONAI",
    "Mask eroded, dilated or shifted by\nnominally ≤2 mm, largest of ten",
    "Voxel rule also applied\nto region membership",
    "Voxels eligible in\nboth arms only",
    "Integer truncation"
  ),
  display_y = c(14.0, 12.8, 10.2, 7.85, 6.85, 5.65, 3.39, 1.92, 0.66)
)
keys <- function(data) paste(data$row, data$contrast, sep = " | ")
origin_rows <- match(keys(origin_keys), keys(tables$attribution))
stopifnot(!anyNA(origin_rows), !anyDuplicated(keys(tables$attribution)))
origins <- cbind(origin_keys, tables$attribution[origin_rows, setdiff(
  names(tables$attribution), names(origin_keys)
)])
origins$heading <- factor(origins$heading, levels = origin_groups)
conversion_row <- origins$row == "3"
origins$label <- sprintf("%s (n = %s)", origins$name, origins$n_evaluable)
changed <- strsplit(origins$changed_n_over_N[conversion_row], "/", fixed = TRUE)[[1]]
stopifnot(length(changed) == 2L, changed[2] == origins$n_evaluable[conversion_row])
origins$label[conversion_row] <- sprintf(
  "%s (%s of %s affected)", origins$name[conversion_row], changed[1], changed[2]
)
stat_columns <- c("median_abs_rel_pct", "abs_rel_q1_pct", "abs_rel_q3_pct", "max_abs_rel_pct")
for (column in stat_columns) {
  origins[[column]] <- as.numeric(origins[[column]])
}
stopifnot(
  with(origins, all(0 <= abs_rel_q1_pct & abs_rel_q1_pct <= median_abs_rel_pct &
                   median_abs_rel_pct <= abs_rel_q3_pct & abs_rel_q3_pct <= max_abs_rel_pct)),
  with(agreement, all(low_log <= estimate_log & estimate_log <= high_log)),
  with(shifts, all(low_log <= estimate_log & estimate_log <= high_log))
)
conversion <- origins[conversion_row, ]
# The annotation carries the direction recorded in the attribution note.
conversion_sign <- sub("^.*[(]([+-])[0-9.]+%[)].*$", "\\1", conversion$note)
stopifnot(conversion_sign %in% c("+", "-"))
conversion_description <- if (as.integer(changed[1]) == 1L) " in one examination" else " maximum"
conversion$label <- sprintf("%s%.0f%%%s", minus(conversion_sign),
                            conversion$max_abs_rel_pct, conversion_description)
conversion$annotation_y <- conversion$display_y + 0.44
origin_headings <- data.frame(
  heading = factor(origin_groups, levels = origin_groups), display_y = c(15.0, 11.55, 8.98, 4.50)
)
origin_palette <- setNames(c("#272727", "#916500", "#00774C", "#747474"), origin_groups)
origin_transform <- scales::pseudo_log_trans(sigma = 0.5, base = 10)

base_size <- 8
theme_ms5 <- theme_minimal(base_size = base_size, base_family = font_family) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(colour = "#E8E8E8", linewidth = 0.17),
    plot.title = element_text(size = 9, face = "bold", lineheight = 1.03, margin = margin(b = 3)),
    plot.subtitle = element_text(size = 7.5, colour = "#444444", lineheight = 1.08,
                                 margin = margin(b = 5)),
    plot.title.position = "plot",
    axis.title = element_text(size = 8),
    axis.title.x = element_text(margin = margin(t = 4)),
    axis.title.y = element_text(margin = margin(r = 5)),
    axis.text = element_text(size = 6.8, colour = "#393939"),
    axis.line = element_line(colour = "#777777", linewidth = 0.22),
    axis.ticks = element_line(colour = "#777777", linewidth = 0.22),
    axis.ticks.length = grid::unit(1, "mm"),
    legend.position = "none",
    plot.margin = margin(2, 2, 2, 2, unit = "mm")
  )

workflow_scales <- list(
  scale_colour_manual(values = state_palette, breaks = states, labels = state_labels, name = NULL),
  scale_shape_manual(values = state_shapes, breaks = states, labels = state_labels, name = NULL)
)
relative_title <- "Re-executed versus original p40 (%, log scale)"
a_y_title <- "Re-executed versus original\np40 (%, log scale)"
a_title <- "a  Agreement of stored and re-measured p40"
a_subtitle <- sprintf(
  paste0("All %d paired examinations. Lines: bias and 95%% limits of agreement in the ",
         "%d different-source pairs, with 95%% confidence bands."),
  nrow(pairs), sum(different_source)
)
a_x_title <- "Geometric mean of the paired values (µm²/s)"
b_title <- "b  Direction by type of difference\nbetween the two series"
b_subtitle <- "Points: examinations. Diamonds: geometric mean\nshift with 95% confidence interval, first two groups."
c_title <- "c  Size of the discrepancy by origin"
c_subtitle <- "Point: median. Thick bar: interquartile range.\nThin line: to the maximum."
c_x_title <- "Absolute relative difference in p40 (%, log scale)"

relative_limits <- pct_to_log(c(-44, 80))
relative_breaks <- c(-30, -20, -10, 0, 10, 25, 50)
a_pct_breaks <- c(-40, relative_breaks, 75)
mean_breaks <- seq(750, 1500, by = 250)
a_mean_limits <- c(665, 1560)
a_label_x <- 1577
origin_breaks <- c(0, 1, 3, 10, 30, 100, 300)
origin_label_x <- origin_transform$inverse(-2.55)
origin_heading_x <- origin_transform$inverse(-2.69)
origin_tick_half_height <- 0.23
agreement_band_fill <- "#E7E7E7"

point_aes <- aes(colour = state, shape = state)
panel_a <- ggplot(pairs, aes(x = geom_mean, y = log_ratio)) +
  geom_rect(
    data = agreement, aes(ymin = low_log, ymax = high_log),
    xmin = -Inf, xmax = Inf, fill = agreement_band_fill, inherit.aes = FALSE
  ) +
  geom_hline(data = agreement, aes(yintercept = estimate_log, linetype = line_type),
             linewidth = 0.37, colour = "#434343") +
  geom_point(data = pairs[pairs$state == states[1], ], mapping = point_aes,
             size = 1.55, alpha = 0.60) +
  geom_point(data = pairs[pairs$state != states[1], ], mapping = point_aes,
             size = 1.65, alpha = 0.95) +
  geom_text(
    data = agreement, aes(y = estimate_log, label = label), x = a_label_x,
    size = 7.1, size.unit = "pt", family = font_family, colour = "#262626",
    hjust = 0, inherit.aes = FALSE
  ) +
  workflow_scales +
  scale_linetype_identity() +
  scale_y_continuous(breaks = pct_to_log(a_pct_breaks), labels = axis_percent(a_pct_breaks)) +
  scale_x_continuous(breaks = mean_breaks) +
  coord_cartesian(xlim = a_mean_limits, ylim = relative_limits, expand = FALSE, clip = "off") +
  labs(title = a_title, subtitle = a_subtitle, x = a_x_title, y = a_y_title) +
  theme_ms5 +
  theme(
    legend.position = "bottom", legend.justification.bottom = "left",
    legend.text = element_text(size = 6.8),
    legend.key.width = grid::unit(3.5, "mm"), legend.key.height = grid::unit(3, "mm"),
    legend.margin = margin(), legend.box.margin = margin(1, 0, 0, 0),
    legend.spacing.x = grid::unit(1.4, "mm"),
    plot.margin = margin(2, 49, 1.5, 2, unit = "mm")
  ) +
  guides(
    colour = guide_legend(nrow = 1, override.aes = list(alpha = 1, size = 1.8)),
    shape = guide_legend(nrow = 1)
  )

panel_b <- ggplot(series, aes(x = log_ratio, y = display_y)) +
  geom_vline(xintercept = 0, colour = "#969696", linewidth = 0.30) +
  geom_point(mapping = point_aes, size = 1.30, alpha = 0.95) +
  geom_errorbar(
    data = shifts, aes(xmin = low_log, xmax = high_log, y = shift_y),
    orientation = "y", width = shift_cap_span, linewidth = 0.36, inherit.aes = FALSE
  ) +
  geom_point(
    data = shifts, aes(x = estimate_log), y = shift_y,
    shape = 18, size = 2.15, colour = "black", inherit.aes = FALSE
  ) +
  workflow_scales +
  facet_wrap(
    vars(group), ncol = 1,
    labeller = as_labeller(setNames(series_labels, series_groups))
  ) +
  scale_x_continuous(
    breaks = pct_to_log(relative_breaks), labels = axis_percent(relative_breaks),
    limits = relative_limits, expand = expansion()
  ) +
  scale_y_continuous(limits = b_ordinate_limits, breaks = NULL, expand = expansion()) +
  labs(title = b_title, subtitle = b_subtitle, x = relative_title, y = NULL) +
  theme_ms5 +
  theme(
    axis.line.y = element_blank(), panel.grid = element_blank(),
    panel.spacing.y = grid::unit(1.8, "mm"),
    strip.text.x = element_text(size = 7.2, hjust = 0, lineheight = 1.03, margin = margin(b = 2)),
    plot.margin = margin(2, 3, 2, 2, unit = "mm")
  )

panel_c <- ggplot(origins, aes(y = display_y, colour = heading)) +
  geom_segment(
    aes(x = median_abs_rel_pct, xend = max_abs_rel_pct, yend = display_y),
    linewidth = 0.30
  ) +
  geom_segment(
    aes(x = abs_rel_q1_pct, xend = abs_rel_q3_pct, yend = display_y),
    linewidth = 1.02, lineend = "butt"
  ) +
  geom_point(aes(x = median_abs_rel_pct), size = 1.45) +
  geom_segment(
    aes(x = max_abs_rel_pct, xend = max_abs_rel_pct, y = display_y - origin_tick_half_height,
        yend = display_y + origin_tick_half_height),
    linewidth = 0.30
  ) +
  geom_text(
    aes(x = origin_label_x, label = label), family = font_family,
    size = 7.0, size.unit = "pt", hjust = 0, lineheight = 1.04, colour = "#262626"
  ) +
  geom_text(
    data = conversion, aes(x = max_abs_rel_pct, y = annotation_y, label = label),
    family = font_family, size = 6.8, size.unit = "pt", hjust = 1.03, vjust = 0,
    inherit.aes = FALSE, colour = origin_palette[[origin_groups[2]]]
  ) +
  geom_text(
    data = origin_headings, aes(x = origin_heading_x, label = heading),
    family = font_family, fontface = "bold", size = 7.2, size.unit = "pt", hjust = 0
  ) +
  scale_colour_manual(values = origin_palette) +
  scale_x_continuous(
    transform = origin_transform, breaks = origin_breaks,
    limits = origin_transform$inverse(c(-2.75, origin_transform$transform(345))), expand = expansion()
  ) +
  scale_y_continuous(limits = c(0.20, 15.55), breaks = NULL, expand = expansion()) +
  labs(title = c_title, subtitle = c_subtitle, x = c_x_title, y = NULL) +
  theme_ms5 +
  theme(
    panel.grid = element_blank(), axis.line = element_blank(), axis.ticks.x = element_line(colour = "#777777", linewidth = 0.22),
    axis.title.x = element_text(hjust = 0.76, margin = margin(t = 4)),
    plot.margin = margin(2, 3, 2, 2, unit = "mm")
  )

# Wrap each full plot so the right-hand labels in a do not shrink the lower panels
# and the facet strips in b do not add vertical space to c.
tile <- function(panel) wrap_elements(full = panel, clip = FALSE)
bottom <- tile(panel_b) + tile(panel_c) + plot_layout(widths = c(0.45, 0.55))
figure <- (tile(panel_a) / bottom) +
  plot_layout(heights = c(0.44, 0.56)) +
  plot_annotation(theme = theme(plot.background = element_rect(fill = "white", colour = NA)))

width_mm <- 170
height_mm <- 165
dpi <- 600
ggsave(file.path(out_dir, "figure3.png"), figure, width = width_mm, height = height_mm,
       units = "mm", dpi = dpi, device = ragg::agg_png, bg = "white")
ggsave(file.path(out_dir, "figure3.svg"), figure, width = width_mm, height = height_mm,
       units = "mm", device = svglite::svglite, bg = "white")
ggsave(file.path(out_dir, "figure3.pdf"), figure, width = width_mm, height = height_mm,
       units = "mm", device = grDevices::cairo_pdf, family = font_family, bg = "white")

# Keep the native clips and draw order while declaring SVG panels and data marks.
declare_svg_roles <- function(path) {
  svg <- xml2::read_xml(path)
  canvas <- xml2::xml_find_first(svg, "/*/*[local-name()='g' and @class='svglite']")
  nodes <- xml2::xml_children(canvas)
  titles <- vapply(strsplit(c(a_title, b_title, c_title), "\n", fixed = TRUE), `[`, "", 1L)
  title_node <- vapply(titles, function(title) {
    found <- which(vapply(nodes, function(node) {
      children <- xml2::xml_children(node)
      any(xml2::xml_name(children) == "text" & xml2::xml_text(children) == title)
    }, logical(1)))
    stopifnot(length(found) == 1L)
    found
  }, integer(1))
  stopifnot(all(diff(title_node) > 0), title_node[3] == length(nodes))

  wrap_svg <- function(elements, attribute, value) {
    group <- xml2::xml_add_sibling(elements[[1]], "g", .where = "before")
    xml2::xml_set_attr(group, attribute, value)
    for (element in elements) {
      xml2::xml_remove(element, free = FALSE)
      xml2::xml_add_child(group, element, .copy = FALSE)
    }
  }
  panel_nodes <- lapply(seq_along(titles), function(i) {
    # Retain the SVG device's stylesheet and canvas background outside the panels.
    nodes[seq.int(c(2L, title_node)[i] + 1L, title_node[i])]
  })

  a <- xml2::xml_children(nodes[[title_node[1]]])
  first_band <- which(xml2::xml_name(a) == "rect" &
                         grepl(agreement_band_fill, xml2::xml_attr(a, "style"), fixed = TRUE))[1]
  first_label <- which(xml2::xml_name(a) == "text")[1]
  stopifnot(first_label - first_band == 2L * nrow(agreement) + nrow(pairs))
  wrap_svg(a[seq.int(first_band, first_label - 1L)], "data-role", "data")

  b_facets <- Filter(function(node) {
    marks <- xml2::xml_name(xml2::xml_children(node))
    any(marks == "polygon") && !any(marks == "text")
  }, panel_nodes[[2]])
  stopifnot(length(b_facets) == length(series_groups))
  for (i in seq_along(b_facets)) {
    marks <- xml2::xml_children(b_facets[[i]])
    # Every facet starts with the zero reference. Summarized facets contain
    # a diamond and the three native SVG polylines of the interval and caps.
    stopifnot(xml2::xml_name(marks[[1]]) == "line",
              length(marks) == 1L + series_counts[i] +
                4L * (series_groups[i] %in% shifts$group))
    wrap_svg(marks[-1L], "data-role", "data")
  }

  c_marks <- Filter(function(node) {
    any(xml2::xml_name(xml2::xml_children(node)) == "circle")
  }, panel_nodes[[3]])
  stopifnot(length(c_marks) == 1L)
  c_children <- xml2::xml_children(c_marks[[1]])
  first_label <- which(xml2::xml_name(c_children) == "text")[1]
  stopifnot(first_label - 1L == 4L * nrow(origins))
  wrap_svg(c_children[seq_len(first_label - 1L)], "data-role", "data")
  for (i in seq_along(panel_nodes)) wrap_svg(panel_nodes[[i]], "data-panel", letters[i])
  xml2::write_xml(svg, path)
}
declare_svg_roles(file.path(out_dir, "figure3.svg"))

# TSV source rows count data records from 1, excluding the header. The x/y
# columns carry plotting coordinates. The value column retains the data units.
trace <- function(panel, mark, id, file, row, columns, source_values = "", value = "",
                  x = NA_real_, y = NA_real_, xend = NA_real_, yend = NA_real_, label = "") {
  data.frame(
    panel = panel, mark = mark, id = id, value = value, x = x, y = y, xend = xend, yend = yend,
    label = gsub("\n", " ", label), source_file = unname(file), source_row = row,
    source_columns = columns, source_values = source_values, stringsAsFactors = FALSE
  )
}
join_fields <- function(...) paste(..., sep = " | ")
record_rows <- function(rows) paste(rows, collapse = ",")
paired_columns <- join_fields(token_col, state_col, original_col, reexecuted_col)
point_sources <- function(points) {
  join_fields(points$token, as.character(points$state), points$original, points$reexecuted)
}
a_trace <- list(
  trace("a", "examination", pairs$token, sources["pairs"], pairs$data_row,
        paired_columns, point_sources(pairs), pairs$relative_pct,
        x = pairs$geom_mean, y = pairs$log_ratio),
  trace("a", "agreement_line", agreement$id, sources["agreement"], agreement$data_row,
        "estimate", agreement$estimate, agreement$estimate,
        x = a_mean_limits[1], xend = a_mean_limits[2],
        y = agreement$estimate_log, yend = agreement$estimate_log),
  trace("a", "confidence_band", agreement$id, sources["agreement"], agreement$data_row,
        "ci_low | ci_high", join_fields(agreement$ci_low, agreement$ci_high),
        join_fields(agreement$ci_low, agreement$ci_high),
        x = a_mean_limits[1], xend = a_mean_limits[2], y = agreement$low_log, yend = agreement$high_log),
  trace("a", "agreement_label", agreement$id, sources["agreement"], agreement$data_row,
        "estimate | ci_low | ci_high",
        join_fields(agreement$estimate, agreement$ci_low, agreement$ci_high),
        join_fields(agreement$estimate, agreement$ci_low, agreement$ci_high),
        x = a_label_x, y = agreement$estimate_log, label = agreement$label),
  trace("a", "legend_label", states, sources["pairs"],
        vapply(states, function(state) record_rows(pairs$data_row[pairs$state == state]), ""),
        state_col, states, as.integer(state_counts), label = state_labels),
  trace("a", "legend_key", states, figure_spec, "state palette and shapes",
        "palette | shapes", join_fields(state_palette, state_shapes),
        join_fields(state_palette, state_shapes)),
  trace("a", "subtitle", "sample_sizes", sources["pairs"],
        record_rows(pairs$data_row), state_col, "all rows | different source series",
        join_fields(nrow(pairs), sum(different_source)), label = a_subtitle),
  trace("a", "x_axis_tick", mean_breaks, figure_spec, "Panel a", "axis design",
        value = mean_breaks, x = mean_breaks, label = as.character(mean_breaks)),
  trace("a", "y_axis_tick_and_grid", a_pct_breaks, figure_spec, "Relative difference", "axis design",
        value = a_pct_breaks, y = pct_to_log(a_pct_breaks), label = axis_percent(a_pct_breaks))
)

has_category <- !is.na(series$category_row)
shift_ci_columns <- "mean_log_ratio_pct_ci_low | mean_log_ratio_pct_ci_high"
shift_ci_values <- join_fields(shifts$mean_log_ratio_pct_ci_low, shifts$mean_log_ratio_pct_ci_high)
b_trace <- list(
  trace("b", "examination", series$token, sources["pairs"], series$data_row, paired_columns,
        point_sources(series), series$relative_pct, x = series$log_ratio, y = series$display_y),
  trace("b", "row_membership", series$token[has_category], sources["categories"],
        category$data_row[series$category_row[has_category]], "examination_token | category",
        join_fields(series$token[has_category], as.character(series$group[has_category])),
        as.character(series$group[has_category]), y = series$display_y[has_category]),
  trace("b", "row_membership", series$token[!has_category], sources["pairs"],
        series$data_row[!has_category], state_col, as.character(series$state[!has_category]),
        as.character(series$group[!has_category]), y = series$display_y[!has_category]),
  trace("b", "zero_reference", series_groups, figure_spec, "Panel b", "axis reference",
        value = 0, x = 0, xend = 0, y = b_ordinate_limits[1], yend = b_ordinate_limits[2]),
  trace("b", "geometric_mean_shift", shifts$group, sources["shifts"], shifts$data_row, "mean_log_ratio_pct",
        shifts$mean_log_ratio_pct, shifts$mean_log_ratio_pct, x = shifts$estimate_log, y = shift_y),
  trace("b", "confidence_interval", shifts$group, sources["shifts"], shifts$data_row, shift_ci_columns,
        shift_ci_values, shift_ci_values, x = shifts$low_log, xend = shifts$high_log, y = shift_y, yend = shift_y),
  trace("b", "confidence_interval_cap", shifts$group, sources["shifts"], shifts$data_row,
        "mean_log_ratio_pct_ci_low", shifts$mean_log_ratio_pct_ci_low, shifts$mean_log_ratio_pct_ci_low,
        x = shifts$low_log, xend = shifts$low_log, y = shift_y - shift_cap_span / 2, yend = shift_y + shift_cap_span / 2),
  trace("b", "confidence_interval_cap", shifts$group, sources["shifts"], shifts$data_row,
        "mean_log_ratio_pct_ci_high", shifts$mean_log_ratio_pct_ci_high, shifts$mean_log_ratio_pct_ci_high,
        x = shifts$high_log, xend = shifts$high_log, y = shift_y - shift_cap_span / 2, yend = shift_y + shift_cap_span / 2),
  trace("b", "row_label", series_groups, sources["pairs"],
        vapply(series_groups, function(group) record_rows(series$data_row[series$group == group]), ""),
        join_fields(token_col, state_col), "membership listed by token under row_membership",
        as.integer(series_counts), label = series_labels),
  trace("b", "x_axis_tick", relative_breaks, figure_spec, "Relative difference", "axis design",
        value = relative_breaks, x = pct_to_log(relative_breaks), label = axis_percent(relative_breaks))
)

origin_ids <- keys(origins)
trace_origin_mark <- function(name, value, data, columns, x, y, xend = NA_real_, yend = NA_real_) {
  trace("c", name, keys(data), sources["attribution"], data$data_row, columns, value, value,
        x = origin_transform$transform(x), y = y,
        xend = origin_transform$transform(xend), yend = yend)
}
c_trace <- list(
  trace_origin_mark("median", origins$median_abs_rel_pct, origins, stat_columns[1],
                       origins$median_abs_rel_pct, origins$display_y),
  trace_origin_mark("interquartile_range", join_fields(origins$abs_rel_q1_pct, origins$abs_rel_q3_pct),
                       origins, join_fields(stat_columns[2], stat_columns[3]),
                       origins$abs_rel_q1_pct, origins$display_y, origins$abs_rel_q3_pct, origins$display_y),
  trace_origin_mark("median_to_maximum", join_fields(origins$median_abs_rel_pct, origins$max_abs_rel_pct),
                       origins, join_fields(stat_columns[1], stat_columns[4]),
                       origins$median_abs_rel_pct, origins$display_y, origins$max_abs_rel_pct, origins$display_y),
  trace_origin_mark("maximum_tick", origins$max_abs_rel_pct, origins, stat_columns[4], origins$max_abs_rel_pct,
                       origins$display_y - origin_tick_half_height, origins$max_abs_rel_pct,
                       origins$display_y + origin_tick_half_height),
  trace("c", "row_label", origin_ids, sources["attribution"], origins$data_row,
        ifelse(conversion_row, "row | contrast | n_evaluable | changed_n_over_N", "row | contrast | n_evaluable"),
        ifelse(conversion_row, join_fields(origin_ids, origins$n_evaluable, origins$changed_n_over_N),
               join_fields(origin_ids, origins$n_evaluable)),
        ifelse(conversion_row, origins$changed_n_over_N, origins$n_evaluable),
        x = origin_transform$transform(origin_label_x), y = origins$display_y, label = origins$label),
  trace("c", "maximum_annotation", keys(conversion), sources["attribution"], conversion$data_row,
        "max_abs_rel_pct | changed_n_over_N | note",
        join_fields(conversion$max_abs_rel_pct, conversion$changed_n_over_N, conversion$note),
        conversion$max_abs_rel_pct, x = origin_transform$transform(conversion$max_abs_rel_pct),
        y = conversion$annotation_y, label = conversion$label),
  trace("c", "group_heading", origin_groups, figure_spec, "Panel c", "group headings",
        x = origin_transform$transform(origin_heading_x), y = origin_headings$display_y, label = origin_groups),
  trace("c", "x_axis_tick", origin_breaks, figure_spec, "Panel c", "axis design",
        value = origin_breaks, x = origin_transform$transform(origin_breaks), label = as.character(origin_breaks))
)

design_text <- rbind(
  trace(letters[1:3], "panel_title", "title", figure_spec, paste("Panel", letters[1:3]),
        "panel title", label = c(a_title, b_title, c_title)),
  trace(c("b", "c"), "subtitle", "description", figure_spec, c("Panel b", "Panel c"),
        "subtitle", label = c(b_subtitle, c_subtitle)),
  trace(c("a", "a", "b", "c"), "axis_title", c("x", "y", "x", "x"), figure_spec,
        c("Panel a", "Relative difference", "Relative difference", "Panel c"),
        "axis title", label = c(a_x_title, a_y_title, relative_title, c_x_title))
)

ledger <- do.call(rbind, c(a_trace, b_trace, c_trace, list(design_text)))
write.table(ledger, file.path(out_dir, "figure3_plotted_values.tsv"),
            sep = "\t", na = "", row.names = FALSE, quote = FALSE, fileEncoding = "UTF-8")
