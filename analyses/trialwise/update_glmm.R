# A common information scale in both games; task-specific nuisance effects.
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3)
cohort <- match.arg(args[2], c("behavior", "imaging"))
d <- read.delim(args[1], stringsAsFactors = FALSE)
if (cohort == "imaging") d <- subset(d, imaging == 1)
d$id <- factor(d$person)
d$g <- as.numeric(d$task == "informative")
d$period <- d$run - 1.5
d$time <- (d$trial - 20) / 20
d$level <- factor(d$programmed, levels = 1:4)
d$symbol <- factor(ifelse(d$g == 1, d$outcome, "D"))
d$latency <- as.numeric(scale(d$rt))
# Posterior mean changes shrink approximately inversely with prior deck exposure.
d$history <- as.numeric(scale(1 / (4 + d$exposure)))
d$x <- d$shift_pp - ave(d$shift_pp, d$id, d$task)
d$xp <- d$x * (1 - d$g)
d$xl <- d$x * d$g
stopifnot(!anyNA(d), !anyDuplicated(d[c("person","task","run","trial")]),
          all(d$stay_next %in% 0:1), all(d$trial %in% 1:39), all(d$shift_pp >= 0),
          all(table(d$id, d$g, d$run) > 0), all(table(d$g, d$level) > 0))
fixed <- stay_next ~ g * (x + level + period + time + I(time^2) + factor(deck) +
                            history + latency + previous) + symbol
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000),
                     check.rankX = "stop.deficient")
random <- c("(1|id) + (1|id:task) + (0+xp|id) + (0+xl|id)",
            "(1|id) + (1|id:task)", "(1|id)")
for (re in random) {
  f <- as.formula(paste(paste(deparse(fixed), collapse=" "), "+", re))
  m <- glmer(f, d, family = binomial(), control = ctrl, nAGQ = 1)
  print(VarCorr(m))
  print(m@optinfo$conv)
  valid <- m@optinfo$conv$opt == 0 && !length(m@optinfo$conv$lme4$messages) && !isSingular(m)
  if (valid) break
}
stopifnot(valid, nobs(m) == nrow(d))
print(summary(m))
terms <- c("x", "g:x")
contr <- rbind(points=c(1,0), letters=c(1,1), letters_minus_points=c(0,1))
est <- drop(contr %*% fixef(m)[terms])
v <- as.matrix(vcov(m))[terms,terms]
se <- sqrt(diag(contr %*% v %*% t(contr)))
res <- data.frame(cohort=cohort, n=nlevels(d$id), pairs=nrow(d), random=re,
                  contrast=rownames(contr), beta=est, se=se, odds_ratio=exp(est),
                  low=exp(est-qnorm(.975)*se), high=exp(est+qnorm(.975)*se),
                  p=2*pnorm(-abs(est/se)))
write.table(res, args[3], sep="\t", quote=FALSE, row.names=FALSE)
print(res)
print(sessionInfo())
