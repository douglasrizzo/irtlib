# Writes the mirt outputs that tests/test_parity_mirt.py compares irtlib with (ADR-0003).
#
# Run from anywhere, with R installed:
#
#   Rscript tests/parity/mirt/generate.R
#
# mirt is loaded from the library named by the IRTLIB_MIRT_LIB environment variable, by default
# ~/.cache/irtlib-parity/R-lib, outside the repository and the user's R library. When the pinned
# mirt version is missing there, the script installs mirt from CRAN with its dependencies, then the
# pinned version from CRAN's source archive over it.
#
# Each case script builds the cases of one JSON file beside it: the response data, mirt's settings
# and mirt's outputs. The JSON writer, tests/parity/json.R, is shared with the catR generator. A
# rerun with the same mirt version writes the same bytes.

MIRT_VERSION <- "1.48"
CRAN <- "https://cloud.r-project.org"

script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  dirname(normalizePath(sub("^--file=", "", file_arg[1])))
}

# Reads the installed DESCRIPTION without loading mirt, so a stale version is never loaded before
# the pinned one replaces it.
has_pinned <- function(lib) {
  nzchar(system.file(package = "mirt", lib.loc = lib)) &&
    as.character(packageVersion("mirt", lib.loc = lib)) == MIRT_VERSION
}

install_mirt <- function(lib) {
  dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  # mirt's dependencies come with the current release; the pinned version then replaces it.
  install.packages("mirt", lib = lib, repos = CRAN, quiet = TRUE)
  if (has_pinned(lib)) {
    return(invisible())
  }
  tarball <- sprintf("mirt_%s.tar.gz", MIRT_VERSION)
  # the current release sits in src/contrib, older ones in its Archive; success is the pinned
  # version being installed, since install.packages can warn without failing
  for (url in c(
    paste0(CRAN, "/src/contrib/", tarball),
    paste0(CRAN, "/src/contrib/Archive/mirt/", tarball)
  )) {
    try(install.packages(url, lib = lib, repos = NULL, type = "source", quiet = TRUE), silent = TRUE)
    if (has_pinned(lib)) {
      return(invisible())
    }
  }
  stop("could not install mirt ", MIRT_VERSION, " into ", lib)
}

lib <- Sys.getenv("IRTLIB_MIRT_LIB", file.path(path.expand("~"), ".cache", "irtlib-parity", "R-lib"))
if (!has_pinned(lib)) {
  install_mirt(lib)
}
stopifnot(has_pinned(lib))
.libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(mirt, lib.loc = lib))
stopifnot(as.character(getNamespaceVersion("mirt")) == MIRT_VERSION)

here <- script_dir()
source(file.path(dirname(here), "json.R"))
for (helper in c(
  "mml_em.R", "item_fit.R", "person_fit.R", "mml_priors.R", "comparison.R", "response_functions.R", "ability.R",
  "classical.R"
)) {
  source(file.path(here, helper))
}

versions <- list(mirt_version = MIRT_VERSION, r_version = R.version.string)
outputs <- list(
  mml_em = mml_em_cases(),
  item_fit = item_fit_cases(),
  person_fit = person_fit_cases(),
  mml_priors = mml_priors_cases(),
  comparison = comparison_cases(),
  response_functions = response_function_cases(),
  ability = ability_cases(),
  classical = classical_cases()
)
for (name in names(outputs)) {
  path <- file.path(here, paste0(name, ".json"))
  write_json(c(versions, outputs[[name]]), path)
  message("wrote ", path)
}

# A response file as R's write.csv writes it, with row names and missing responses, which tests/test_files.py reads
# (ADR-0018).
responses <- data.frame(
  Q1 = c(1L, 0L, NA), Q2 = c(NA, 1L, 1L), "item 3" = c(0L, 0L, 1L),
  check.names = FALSE, row.names = c("ann", "bob", "cy")
)
path <- file.path(here, "responses.csv")
write.csv(responses, path)
message("wrote ", path)
