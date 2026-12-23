# Each invocation fits a single, explicitly named cohort and specification.
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4)
out <- args[2]
stopifnot(dir.create(out, mode = "0700"))
sample_name <- match.arg(args[3], c("behavior", "imaging"))
spec <- match.arg(args[4], c("rank", "schedule", "order", "adjusted", "shape"))
d <- read.delim(args[1], stringsAsFactors = FALSE)
if (sample_name == "imaging") d <- subset(d, imaging == 1)
stopifnot(!anyNA(d), !anyDuplicated(d[c("person","task","run","trial")]),
          all(d$stay_next %in% 0:1), all(d$trial %in% 1:39))
d$id <- factor(d$person)
d$g <- as.numeric(d$task == "informative")
d$period <- d$run - 1.5
d$time <- (d$trial - 20) / 20
d$sequence <- d$points_first - 0.5
d$lev <- if (spec == "rank") d$legacy_level else d$programmed
d$level <- factor(d$lev, levels = 1:4)
d$point_slope <- (1 - d$g) * (d$lev - 2.5)
d$letter_slope <- d$g * (d$lev - 2.5)
d$symbol <- factor(ifelse(d$g == 1, d$outcome, "D"))
d$history <- as.numeric(scale(d$exposure))
d$latency <- as.numeric(scale(d$rt))
stopifnot(all(table(d$id, d$g, d$run) > 0), all(table(d$g, d$level) > 0))
fixed <- switch(spec,
  order = stay_next ~ g * level * sequence + g * (period + time + I(time^2)),
  adjusted = stay_next ~ g * level + g * (period + time + I(time^2) + factor(deck) +
                history + latency + previous) + symbol,
  stay_next ~ g * level + g * (period + time + I(time^2))
)
random <- c("(1|id) + (1|id:task) + (0+point_slope|id) + (0+letter_slope|id)",
            "(1|id) + (0+point_slope|id) + (0+letter_slope|id)",
            "(1|id) + (1|id:task)", "(1|id)")
if (spec == "shape") random <- paste(random[1], "+ (1|id:task:level)")
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000),
                     check.rankX = "stop.deficient")
fit_model <- function(f, re) {
  glmer(as.formula(paste(paste(deparse(f), collapse=" "), "+", re)), d,
        family = binomial(), control = ctrl, nAGQ = 1)
}
valid <- function(m) {
  m@optinfo$conv$opt == 0 && !length(m@optinfo$conv$lme4$messages)
}
# Preserve both level slopes when possible. Record all boundary and convergence checks.
for (re in random) {
  m <- fit_model(fixed, re)
  print(re)
  print(VarCorr(m))
  print(m@optinfo$conv)
  if (valid(m) && !isSingular(m)) break
}
stopifnot(valid(m), !isSingular(m), nobs(m) == nrow(d))
print(summary(m))
saveRDS(m, file.path(out, "model.rds"))
b <- fixef(m)
V <- as.matrix(vcov(m))
design <- function(game, k, seqval = 0) {
  x <- d[d$g == game, ]
  x$level <- factor(k, levels = 1:4)
  x$sequence <- seqval
  mm <- model.matrix(delete.response(terms(fixed)), x)
  stopifnot(identical(colnames(mm), names(b)))
  mm
}
# Fixed log-odds contrasts at zero participant effects, conditional on order.
delta <- function(g, s=0) (design(g, 4, s) - design(g, 1, s))[1, ]
contr <- rbind(points = delta(0), letters = delta(1), points_minus_letters = delta(0)-delta(1))
if (spec == "order") {
  change <- function(g) delta(g, .5) - delta(g, -.5)
  contr <- rbind(contr, points_order = change(0), letters_order = change(1),
                 interaction_order = change(0)-change(1))
}
est <- drop(contr %*% b)
se <- sqrt(diag(contr %*% V %*% t(contr)))
p <- 2*pnorm(-abs(est/se))
res <- data.frame(cohort=sample_name, spec=spec, n=nlevels(d$id), pairs=nrow(d),
                  contrast=rownames(contr), beta=est, se=se, odds_ratio=exp(est),
                  low=exp(est-qnorm(.975)*se), high=exp(est+qnorm(.975)*se), p=p,
                  holm_three=c(p.adjust(p[1:3],"holm"),p.adjust(p[-(1:3)],"holm")))
store <- function(x,name) write.table(x,file.path(out,name),sep="\t",quote=FALSE,row.names=FALSE)
store(res,"effects.tsv")
# Integrate over the estimated normal random effects using deterministic normal quantiles.
vc <- as.data.frame(VarCorr(m))
var <- setNames(vc$vcov,vc$var1)
z <- qnorm(((1:400)-.5)/400)
rates <- lapply(0:1, function(g) do.call(rbind,lapply(1:4, function(k) {
  w <- c("(Intercept)"=1, point_slope=(1-g)*(k-2.5), letter_slope=g*(k-2.5))
  sd_re <- sqrt(sum(var*w[names(var)]^2))
  eta <- drop(design(g,k) %*% b)
  prob <- rowMeans(plogis(outer(eta,sd_re*z,"+")))
  rows <- d$g == g & d$lev == k
  data.frame(cohort=sample_name,spec=spec,game=c("points","letters")[g+1],level=k,
             pairs=sum(rows), observed=mean(d$stay_next[rows]),
             predicted=mean(tapply(prob,d$id[d$g==g],mean)))
})))
store(do.call(rbind,rates),"rates.tsv")
reduced <- if (spec=="order") update(fixed, . ~ . - g:level:sequence) else update(fixed, . ~ . - g:level)
null <- fit_model(reduced,re)
print(null@optinfo$conv)
lr <- anova(null,m,test="Chisq")
print(lr)
stopifnot(valid(null), !isSingular(null), lr$Df[2]==3)
store(data.frame(cohort=sample_name,spec=spec,random=re,stat=lr$Chisq[2],
                 df=lr$Df[2],p=lr[["Pr(>Chisq)"]][2]),"omnibus.tsv")
# Check the three-dimensional profile on equal-person raw stay rates.
# Use a Hotelling F reference (approximate normality of participant contrasts).
if (spec == "schedule") {
  cells <- with(d, tapply(stay_next, list(id, g, level), mean))
  stopifnot(all(is.finite(cells)))
  profile <- (cells[,1,] - cells[,2,]) %*% contr.helmert(4)
  n <- nrow(profile)
  zbar <- colMeans(profile)
  f <- (n-3)/(3*(n-1)) * n * drop(crossprod(zbar, solve(cov(profile),zbar)))
  store(data.frame(n=n,stat=f,df1=3,df2=n-3,p=pf(f,3,n-3,lower.tail=FALSE)),
        "participant_profile.tsv")
}
print(sessionInfo())
