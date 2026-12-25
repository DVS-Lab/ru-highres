# Reopen validated fits; keep every record for a person together.
suppressPackageStartupMessages(library(lme4))
root <- file.path(Sys.getenv("N"),"study19")
work <- Sys.getenv("W")
out <- file.path(work,"export")
cache <- file.path(work,"jack")
dir.create(cache,showWarnings=FALSE,mode="0700")
events <- read.delim(file.path(root,"events.tsv"))
store <- function(x,name) write.table(x,file.path(out,paste0("stay_",name,".tsv")),
                                       sep="\t",row.names=FALSE,quote=FALSE,na="")
ctrl <- glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=200000),check.rankX="stop.deficient")
grad <- function(m) {
  v <- m@optinfo$derivs$gradient
  if(length(v)) max(abs(v)) else NA_real_
}
diagrow <- function(m) data.frame(n=nlevels(m@frame$id),pairs=nobs(m),singular=isSingular(m),
     code=m@optinfo$conv$opt,messages=length(m@optinfo$conv$lme4$messages),
     gradient=grad(m),optimizer=m@optinfo$optimizer,logLik=as.numeric(logLik(m)))
run <- function(spec) {
  folder <- file.path(root,spec)
  fit <- readRDS(file.path(folder,"model.rds"))
  lr <- read.delim(file.path(folder,"omnibus.tsv"))
  effects <- read.delim(file.path(folder,"effects.tsv"))
  rates <- read.delim(file.path(folder,"rates.tsv"))
  d <- model.frame(fit)
  stopifnot(nrow(d)==2769,all(as.character(d$id)==events$person),all(d$stay_next==events$stay_next),
            all(d$level==if (spec=="rank") events$legacy_level else events$programmed),
            all(d$g==(events$task=="informative")),all(d$period==events$run-1.5),
            all(d$time==(events$trial-20)/20),!isSingular(fit))
  if (spec=="order") stopifnot(all(d$sequence==events$points_first-.5))
  f <- formula(fit)
  environment(f) <- environment()
  nullf <- if(spec=="order") update(f,.~.-g:level:sequence) else update(f,.~.-g:level)
  nf <- file.path(cache,paste0(spec,"-reduced.rds"))
  if (!file.exists(nf)) saveRDS(glmer(nullf,d,control=ctrl,family=binomial(),nAGQ=1),nf)
  null <- readRDS(nf)
  LR <- 2*(as.numeric(logLik(fit))-as.numeric(logLik(null)))
  print(c(spec,LR,lr$stat))
  stopifnot(abs(LR-lr$stat)<.005)
  tests <- cbind(lr,diagrow(fit),reduced_singular=isSingular(null),
                 reduced_code=null@optinfo$conv$opt,reduced_messages=length(null@optinfo$conv$lme4$messages),
                 reduced_gradient=grad(null),recomputed=LR,
                 formula=paste(deparse(f),collapse=" "))
  b <- fixef(fit)
  V <- as.matrix(vcov(fit))
  X <- function(g,k,s=0) {
    a <- d[d$g==g,]
    a$level <- factor(k,levels=1:4)
    a$sequence <- s
    m <- model.matrix(delete.response(terms(reformulas::nobars(f))),a)
    stopifnot(identical(colnames(m),names(b)))
    m
  }
  delta <- function(g,s=0) (X(g,4,s)-X(g,1,s))[1,]
  C <- rbind(delta(0),delta(1),delta(0)-delta(1))
  if (spec=="order") {
    change <- function(g) delta(g,.5)-delta(g,-.5)
    C <- rbind(C,change(0),change(1),change(0)-change(1))
  }
  stopifnot(max(abs(C%*%b-effects$beta))<1e-7)
  rownames(C) <- effects$contrast
  cv <- C%*%V%*%t(C)
  covar <- data.frame(spec,expand.grid(row=rownames(C),col=rownames(C)),value=c(cv))
  stopifnot(max(abs(sqrt(diag(cv))-effects$se))<1e-7)
  v <- as.data.frame(VarCorr(fit))
  z <- qnorm(((1:400)-.5)/400)
  margins <- do.call(rbind,lapply(1:8,function(i){
    g <- (i-1)%/%4
    k <- (i-1)%%4+1
    vec <- c("(Intercept)"=1,point_slope=(1-g)*(k-2.5),letter_slope=g*(k-2.5))
    sd <- sqrt(sum(v$vcov*vec[v$var1]^2))
    x <- X(g,k)
    id <- d$id[d$g==g]
    w <- 1/as.numeric(table(id)[id])/nlevels(id)
    prob <- plogis(outer(drop(x%*%b),sd*z,"+"))
    pred <- sum(w*rowMeans(prob))
    J <- crossprod(x,w*rowMeans(prob*(1-prob)))
    se <- sqrt(drop(t(J)%*%V%*%J))
    stopifnot(abs(pred-rates$predicted[i])<1e-8)
    raw <- tapply(d$stay_next[d$g==g & d$level==k],droplevels(d$id[d$g==g & d$level==k]),mean)
    stopifnot(length(raw)==19)
    ci <- t.test(raw)$conf.int
    data.frame(rates[i,],low=pred-1.96*se,high=pred+1.96*se,equal=mean(raw),equal_low=ci[1],equal_high=ci[2])
  }))
  list(lr=tests,conditional=effects,covariance=covar,margins=margins)
}
results <- lapply(c("schedule","rank","order"),run)
for (key in names(results[[1]])) store(do.call(rbind,lapply(results,"[[",key)),key)
m <- readRDS(file.path(root,"schedule","model.rds"))
d <- model.frame(m)
cells <- with(d,tapply(stay_next,list(id,g,level),mean))
profile <- (cells[,1,]-cells[,2,])%*%contr.helmert(4)
test <- function(x) {
  n <- nrow(x)
  y <- colMeans(x)
  (n-3)/(3*(n-1))*n*drop(crossprod(y,solve(cov(x),y)))
}
set.seed(261227)
cal <- function(x,method) {
  y <- scale(x,scale=FALSE)
  f <- test(x)
  draws <- replicate(9999,test(y[sample.int(nrow(x),replace=TRUE),]))
  loo <- sapply(1:nrow(x),function(i)test(x[-i,]))
  data.frame(method,F=f,reference=pf(f,3,16,lower.tail=FALSE),boot_p=(1+sum(draws>=f))/10000,
             loo_min=min(loo),loo_max=max(loo))
}
raw <- cal(profile,"equal_person")
stopifnot(abs(raw$F-read.delim(file.path(root,"schedule","participant_profile.tsv"))$stat)<1e-8)
store(raw,"profile")
idx <- grep("g:level",names(fixef(m)))
stopifnot(length(idx)==3)
# Pseudo-values for the three interaction coefficients, not a bootstrap LR.
jack <- parallel::mclapply(1:19,function(i){
  path <- file.path(cache,paste0("jack",i,".rds"))
  if (!file.exists(path)) {
    dd <- droplevels(d[as.integer(d$id)!=i,])
    fm <- formula(m)
    environment(fm) <- environment()
    tmp <- glmer(fm,dd,control=ctrl,family=binomial(),nAGQ=1)
    saveRDS(cbind(diagrow(tmp),as.data.frame(t(fixef(tmp)[idx]))),path)
  }
  readRDS(path)
},mc.cores=8)
df <- do.call(rbind,jack)
stopifnot(all(df$code==0),all(df$n==18))
b <- fixef(m)[idx]
vals <- as.matrix(df[,9:11])
colnames(vals) <- names(b)
pseudo <- sweep(-18*vals,2,19*b,"+")
store(rbind(raw,cal(pseudo,"schedule_jackknife")),"profile")
store(data.frame(term=names(b),beta=b,minimum=apply(vals,2,min),maximum=apply(vals,2,max),
                 singular=sum(df$singular),messages=sum(df$messages),maxgradient=max(df$gradient)),"jack")
print(sessionInfo())
