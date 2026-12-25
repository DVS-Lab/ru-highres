# Run with Rscript --vanilla from the restricted output directory.
suppressPackageStartupMessages(library(lme4))
options(warn=1)
set.seed(261230)
z <- read.delim("choice.tsv")
z$A <- as.numeric(z$task=="affective")
z$I <- 1-z$A
z$t <- (z$trial-20)/20
z$t2 <- z$t^2
z$deck <- factor(z$deck)
z$run <- factor(z$run)
scale_run <- function(v) as.numeric(scale(v))
for (k in c("rt","fd","exposure","shift_pp","surprise_bits","programmed","legacy_level")) {
  z[[k]] <- ave(z[[k]],z$subject,z$run,z$task,FUN=scale_run)
}
for (k in 2:4) z[[paste0("point",k)]] <- as.integer(z$A==1 & z$points==k)
z <- subset(z,!is.na(stay_next))
spec <- list(
  primary=c("shift_pp","pattern"),
  behavior=c("shift_pp"),
  surprise=c("surprise_bits","pattern"),
  probability=c("programmed","pattern"),
  legacy=c("legacy_level","pattern"),
  vs=c("shift_pp","ventral"),
  ah=c("shift_pp","anterior"),
  means=c("shift_pp","ventral","anterior"),
  beyond=c("shift_pp","pattern","ventral","anterior"),
  decision=c("shift_pp","decision_adjusted"),
  main_vs=c("shift_pp","ventral"),
  main_ah=c("shift_pp","anterior"),
  main_U=c("shift_pp"), main_S=c("surprise_bits"),
  main_P=c("programmed"), main_rank=c("legacy_level")
)
build <- function(key) {
  d <- if(startsWith(key,"main")) z else z[!is.na(z$pattern),]
  d$info <- ifelse(d$I==1,d[[spec[[key]][1]]],0)
  label <- spec[[key]][-1]
  terms <- c("task*(run+t+t2+prior+known+deck+exposure+rt+fd)","point2","point3","point4","info")
  for (u in label) {
    d[[paste0(u,"A")]] <- d$A*d[[u]]
    d[[paste0(u,"I")]] <- d$I*d[[u]]
    terms <- c(terms,paste0(u,c("A","I")))
  }
  list(d=d,terms=terms,lead=if(length(label)) label[1] else "")
}
estimate <- function(b,structure=NULL) {
  d <- b$d
  lev <- if (b$lead=="") c("intercept","fixed") else c("slopes","intercept","fixed")
  if (!is.null(structure)) lev <- structure
  for (st in lev) {
    random <- switch(st,slopes=c("(1|subject)",paste0("(0+",b$lead,c("A","I"),"|subject)")),
                     intercept="(1|subject)",fixed=NULL)
    f <- reformulate(c(b$terms,random),response="stay_next")
    if (st=="fixed") {
      model <- glm(f,d,family=binomial())
      cf <- coef(model)
      lp <- predict(model)
    } else {
      model <- try(suppressMessages(glmer(f,d,family=binomial(),control=glmerControl(
        optimizer="bobyqa",calc.derivs=TRUE,optCtrl=list(maxfun=50000)))),silent=TRUE)
      if (inherits(model,"try-error")) next
      if (is.null(structure) && (isSingular(model) || length(model@optinfo$conv$lme4$messages))) next
      cf <- fixef(model)
      lp <- predict(model,re.form=NA)
    }
    stopifnot(all(is.finite(cf)))
    C <- diag(length(cf))
    rownames(C) <- names(cf)
    if(b$lead!="") {
      contrast <- C[paste0(b$lead,"A"),]-C[paste0(b$lead,"I"),]
      C <- rbind(C,interaction=contrast)
    }
    est <- drop(C%*%cf)
    se <- sqrt(diag(C%*%as.matrix(vcov(model))%*%t(C)))
    ame <- rep(NA_real_,length(est))
    if (b$lead!="") {
      for(k in c("A","I")) {
        nm <- paste0(b$lead,k)
        rows <- d[[k]]==1
        ame[match(nm,names(est))] <- mean(plogis(lp[rows]+cf[nm])-plogis(lp[rows]))
      }
      ame[length(est)] <- ame[match(paste0(b$lead,"A"),names(est))]-ame[match(paste0(b$lead,"I"),names(est))]
    }
    return(data.frame(term=names(est),estimate=as.numeric(est),se=se,ame=ame,
           odds=exp(est),low=exp(est-1.96*se),high=exp(est+1.96*se),
           p=2*pnorm(-abs(est/se)),structure=st,n=length(unique(d$subject)),pairs=nrow(d),
           deviance=-2*as.numeric(logLik(model)),aic=AIC(model)))
  }
  stop("No fit")
}
fits <- parallel::mclapply(names(spec),function(key) {
  m <- estimate(build(key))
  message(key,": ",m$structure[1])
  transform(m,model=key)
},mc.cores=6,mc.preschedule=FALSE)
stopifnot(all(vapply(fits,is.data.frame,logical(1))))
tab <- do.call(rbind,fits)
tab$holm7 <- NA_real_
idx <- with(tab,(model=="primary" & term %in% c("patternA","patternI")) |
      (term=="interaction" & model %in% c("vs","ah","beyond","surprise","probability")))
stopifnot(sum(idx)==7)
tab$holm7[idx] <- p.adjust(tab$p[idx],"holm")
write.table(tab,"export/mixed.tsv",row.names=FALSE,sep="\t",quote=FALSE)
b <- build("primary")
people <- unique(b$d$subject)
st <- tab$structure[tab$model=="primary"][1]
deletions <- parallel::mclapply(people,function(s) {
  sub <- b
  sub$d <- sub$d[sub$d$subject!=s,]
  estimate(sub,st)
},mc.cores=6)
stopifnot(all(vapply(deletions,is.data.frame,logical(1))))
jack <- do.call(rbind,lapply(c("patternA","patternI","interaction"),function(nm) {
  theta <- tab$estimate[tab$model=="primary" & tab$term==nm]
  vals <- vapply(deletions,function(m)m$estimate[m$term==nm],numeric(1))
  pseudo <- length(vals)*theta-(length(vals)-1)*vals
  res <- replicate(5000,mean(sample(pseudo,replace=TRUE)))
  data.frame(term=nm,theta=theta,loo_min=min(vals),loo_max=max(vals),cluster_se=sd(pseudo)/sqrt(length(vals)),
             low=quantile(res,.025),high=quantile(res,.975))
}))
write.table(jack,"export/cluster.tsv",row.names=FALSE,sep="\t",quote=FALSE)
message("Done")
