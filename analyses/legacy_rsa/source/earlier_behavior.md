# Earlier MATLAB behavior code

Separate historical high-resolution study scripts. See [provenance](../README.md).
These use next-observed-choice comparisons after dropping misses, which is
not identical to requiring adjacent trials. Do not reuse the denominators,
run selections or missing-trial rules without checking them.

## stay_or_switch.m

```matlab
function stay_or_switch(subj)

if ~ischar(subj)
    subj = num2str(subj);
end

try

    maindir = pwd;
    outdir = fullfile(maindir,'Stay_or_switch',subj);
    if ~exist(outdir,'dir')
        mkdir(outdir);
    end

%% load files %%%
    a1_file = fullfile(maindir,'BehavioralData',subj,[ subj '_afffeedback_1.mat']);
    if exist(a1_file,'file')
        load(a1_file);
        a1_data = data;
        a3_file = fullfile(maindir,'BehavioralData',subj,[ subj '_afffeedback_3.mat']);
        load(a3_file);
        a3_data = data;

        i2_file = fullfile(maindir,'BehavioralData',subj,[ subj '_inffeedback_2.mat']);
        load(i2_file);
        i2_data = data;
        i4_file = fullfile(maindir,'BehavioralData',subj,[ subj '_inffeedback_4.mat']);
        load(i4_file);
        i4_data = data;
        cbtype = {'a', 'i', 'a', 'i'};
    else
        a2_file = fullfile(maindir,'BehavioralData',subj,[ subj '_afffeedback_2.mat']);
        if ~exist(a2_file,'file')
            disp('cannot find data!');
            return;
        end
        load(a2_file);
        a2_data = data;
        a4_file = fullfile(maindir,'BehavioralData',subj,[ subj '_afffeedback_4.mat']);
        load(a4_file);
        a4_data = data;

        i1_file = fullfile(maindir,'BehavioralData',subj,[ subj '_inffeedback_1.mat']);
        load(i1_file);
        i1_data = data;
        i3_file = fullfile(maindir,'BehavioralData',subj,[ subj '_inffeedback_3.mat']);
        load(i3_file);
        i3_data = data;
        cbtype = {'i', 'a', 'i', 'a'};
    end

    ntrials = length(data);
    [D1_DKXZ, D2_DKXZ, D3_DKXZ, pD1_DKXZ, pD2_DKXZ, pD3_DKXZ] = deal(zeros(80,4)); %80 is # of trials and 4 is number of outcomes
    p_bits = deal(zeros(80,1));
    D1_DKXZ(1,:) = [1 1 1 1];     %4 possible points
    D2_DKXZ(1,:) = [1 1 1 1];
    D3_DKXZ(1,:) = [1 1 1 1];
    pD1_DKXZ(1,:) = D1_DKXZ(1,:)/sum(D1_DKXZ(1,:),2);    %sum(D1_DKXZ(1,:),2)= 4 so 1/4 sum(A,2) works on successive elements in the rows of A and returns a column vector of the sums of each row.
    pD2_DKXZ(1,:) = D2_DKXZ(1,:)/sum(D2_DKXZ(1,:),2);    %sum(A,1) works on successive elements in the columns of A and returns a row vector of the sums of each column.
    pD3_DKXZ(1,:) = D3_DKXZ(1,:)/sum(D3_DKXZ(1,:),2);
    inf_count = 0;

    for r = 1:4
%%---------INFORMATIVE FEEDBACK--------%%
        trial_fb = zeros(ntrials,3); %deckchoice, fb_value, tnum
        if strcmp(cbtype{r},'i')
            eval(['data = i' num2str(r) '_data;']);
            for i = 1:ntrials;
                trial_fb(i,3) = i;
                inf_count = inf_count + 1;

                if data(i).lapse
                    disp('filling lapse')   %subsequent row equals the previous row
                    D1_DKXZ(inf_count+1,:) = D1_DKXZ(inf_count,:);
                    D2_DKXZ(inf_count+1,:) = D2_DKXZ(inf_count,:);
                    D3_DKXZ(inf_count+1,:) = D3_DKXZ(inf_count,:);
                    pD1_DKXZ(inf_count+1,:) = pD1_DKXZ(inf_count,:);
                    pD2_DKXZ(inf_count+1,:) = pD2_DKXZ(inf_count,:);
                    pD3_DKXZ(inf_count+1,:) = pD3_DKXZ(inf_count,:);
                else
                    trial_fb(i,3) = i;
                    trial_fb(i,1) = data(i).deckchoice;

                    if data(i).deckchoice == 1;
                        if strcmp(data(i).choice,'D')
                            D1_DKXZ(inf_count+1,1) = D1_DKXZ(inf_count,1) + 1;
                            D1_DKXZ(inf_count+1,2) = D1_DKXZ(inf_count,2);
                            D1_DKXZ(inf_count+1,3) = D1_DKXZ(inf_count,3);
                            D1_DKXZ(inf_count+1,4) = D1_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD1_DKXZ(inf_count,1));   %pD1_DKXZ(inf_count,1)=4 so 1/4
                        elseif strcmp(data(i).choice,'K')
                            D1_DKXZ(inf_count+1,1) = D1_DKXZ(inf_count,1);
                            D1_DKXZ(inf_count+1,2) = D1_DKXZ(inf_count,2) + 1;
                            D1_DKXZ(inf_count+1,3) = D1_DKXZ(inf_count,3);
                            D1_DKXZ(inf_count+1,4) = D1_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD1_DKXZ(inf_count,2));

                        elseif strcmp(data(i).choice,'X')
                            D1_DKXZ(inf_count+1,1) = D1_DKXZ(inf_count,1);
                            D1_DKXZ(inf_count+1,2) = D1_DKXZ(inf_count,2);
                            D1_DKXZ(inf_count+1,3) = D1_DKXZ(inf_count,3) + 1;
                            D1_DKXZ(inf_count+1,4) = D1_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD1_DKXZ(inf_count,3));

                        elseif strcmp(data(i).choice,'Z')
                            D1_DKXZ(inf_count+1,1) = D1_DKXZ(inf_count,1);
                            D1_DKXZ(inf_count+1,2) = D1_DKXZ(inf_count,2);
                            D1_DKXZ(inf_count+1,3) = D1_DKXZ(inf_count,3);
                            D1_DKXZ(inf_count+1,4) = D1_DKXZ(inf_count,4) + 1;


                            p_bits(inf_count,1) = log2(1/pD1_DKXZ(inf_count,4));
                        end

                        pD1_DKXZ(inf_count+1,:) = D1_DKXZ(inf_count+1,:)/sum(D1_DKXZ(inf_count+1,:),2);
                        pD2_DKXZ(inf_count+1,:) = pD2_DKXZ(inf_count,:);
                        pD3_DKXZ(inf_count+1,:) = pD3_DKXZ(inf_count,:);
                        D2_DKXZ(inf_count+1,:) = D2_DKXZ(inf_count,:);
                        D3_DKXZ(inf_count+1,:) = D3_DKXZ(inf_count,:);

                    elseif data(i).deckchoice == 2
                        if strcmp(data(i).choice,'D')
                            D2_DKXZ(inf_count+1,1) = D2_DKXZ(inf_count,1) + 1;
                            D2_DKXZ(inf_count+1,2) = D2_DKXZ(inf_count,2);
                            D2_DKXZ(inf_count+1,3) = D2_DKXZ(inf_count,3);
                            D2_DKXZ(inf_count+1,4) = D2_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD2_DKXZ(inf_count,1));
                        elseif strcmp(data(i).choice,'K')
                            D2_DKXZ(inf_count+1,1) = D2_DKXZ(inf_count,1);
                            D2_DKXZ(inf_count+1,2) = D2_DKXZ(inf_count,2) + 1;
                            D2_DKXZ(inf_count+1,3) = D2_DKXZ(inf_count,3);
                            D2_DKXZ(inf_count+1,4) = D2_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD2_DKXZ(inf_count,2));
                        elseif strcmp(data(i).choice,'X')
                            D2_DKXZ(inf_count+1,1) = D2_DKXZ(inf_count,1);
                            D2_DKXZ(inf_count+1,2) = D2_DKXZ(inf_count,2);
                            D2_DKXZ(inf_count+1,3) = D2_DKXZ(inf_count,3) + 1;
                            D2_DKXZ(inf_count+1,4) = D2_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD2_DKXZ(inf_count,3));
                        elseif strcmp(data(i).choice,'Z')
                            D2_DKXZ(inf_count+1,1) = D2_DKXZ(inf_count,1);
                            D2_DKXZ(inf_count+1,2) = D2_DKXZ(inf_count,2);
                            D2_DKXZ(inf_count+1,3) = D2_DKXZ(inf_count,3);
                            D2_DKXZ(inf_count+1,4) = D2_DKXZ(inf_count,4) + 1;

                            p_bits(inf_count,1) = log2(1/pD2_DKXZ(inf_count,4));
                        end
                        pD2_DKXZ(inf_count+1,:) = D2_DKXZ(inf_count+1,:)/sum(D2_DKXZ(inf_count+1,:),2);
                        pD1_DKXZ(inf_count+1,:) = pD1_DKXZ(inf_count,:);
                        pD3_DKXZ(inf_count+1,:) = pD3_DKXZ(inf_count,:);
                        D1_DKXZ(inf_count+1,:) = D1_DKXZ(inf_count,:);
                        D3_DKXZ(inf_count+1,:) = D3_DKXZ(inf_count,:);

                    elseif data(i).deckchoice == 3
                        if strcmp(data(i).choice,'D')
                            D3_DKXZ(inf_count+1,1) = D3_DKXZ(inf_count,1) + 1;
                            D3_DKXZ(inf_count+1,2) = D3_DKXZ(inf_count,2);
                            D3_DKXZ(inf_count+1,3) = D3_DKXZ(inf_count,3);
                            D3_DKXZ(inf_count+1,4) = D3_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD3_DKXZ(inf_count,1));
                        elseif strcmp(data(i).choice,'K')
                            D3_DKXZ(inf_count+1,1) = D3_DKXZ(inf_count,1);
                            D3_DKXZ(inf_count+1,2) = D3_DKXZ(inf_count,2) + 1;
                            D3_DKXZ(inf_count+1,3) = D3_DKXZ(inf_count,3);
                            D3_DKXZ(inf_count+1,4) = D3_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD3_DKXZ(inf_count,2));
                        elseif strcmp(data(i).choice,'X')
                            D3_DKXZ(inf_count+1,1) = D3_DKXZ(inf_count,1);
                            D3_DKXZ(inf_count+1,2) = D3_DKXZ(inf_count,2);
                            D3_DKXZ(inf_count+1,3) = D3_DKXZ(inf_count,3) + 1;
                            D3_DKXZ(inf_count+1,4) = D3_DKXZ(inf_count,4);

                            p_bits(inf_count,1) = log2(1/pD3_DKXZ(inf_count,3));
                        elseif strcmp(data(i).choice,'Z')
                            D3_DKXZ(inf_count+1,1) = D3_DKXZ(inf_count,1);
                            D3_DKXZ(inf_count+1,2) = D3_DKXZ(inf_count,2);
                            D3_DKXZ(inf_count+1,3) = D3_DKXZ(inf_count,3);
                            D3_DKXZ(inf_count+1,4) = D3_DKXZ(inf_count,4) + 1;

                            p_bits(inf_count,1) = log2(1/pD3_DKXZ(inf_count,4));
                        end
                        pD3_DKXZ(inf_count+1,:) = D3_DKXZ(inf_count+1,:)/sum(D3_DKXZ(inf_count+1,:),2);
                        pD2_DKXZ(inf_count+1,:) = pD2_DKXZ(inf_count,:);
                        pD1_DKXZ(inf_count+1,:) = pD1_DKXZ(inf_count,:);
                        D2_DKXZ(inf_count+1,:) = D2_DKXZ(inf_count,:);
                        D1_DKXZ(inf_count+1,:) = D1_DKXZ(inf_count,:);
                    end
                end

                trial_fb(i,2) = p_bits(inf_count,1);
            end
            if strcmp(cbtype{r},'i')
                tmp_v = trial_fb;
                tmp_v(~tmp_v(:,2),:) = [];    % only affect trials where there are 0 ~means negative sign, not equal to; anything in the second column = 0 or empty will
                tmp_b = tmp_v(:,2);   %then make tmp_b represent second column of tmp_v

                % converts the pbits to percentile then to a number betw 1-4
                tmp_b(tmp_b >= prctile(tmp_b,75)) = 4;    %prctile(X,p)
                tmp_b(tmp_b >= prctile(tmp_b,50) & tmp_b < prctile(tmp_b,75)) = 3;
                tmp_b(tmp_b >= prctile(tmp_b,25) & tmp_b < prctile(tmp_b,50)) = 2;
                tmp_b(tmp_b < prctile(tmp_b,25)) = 1;

                tmp_v(:,2) = tmp_b;
                trial_fb2 = trial_fb;
                trial_fb2(tmp_v(:,3),2) = tmp_b;  %make the 2nd column of trial_fb2 equal tmp_b (which is i x 1) must match 3rd column of tmp_v

                trial_fb2(~trial_fb2(:,2),:) = [];  % column 2 not 1 but should make no difference

            else
            trial_fb(~trial_fb(:,2),:) = [];
            end

            Output = deal(zeros(length(trial_fb2),3));

            Output(:,1) =  trial_fb2(:,1);
            Output(:,2) =  trial_fb2(:,2);
            for t = 1:length(Output)-1
                if Output(t+1,1) == Output(t,1);
                    Output(t,3) = 0;
                else Output(t,3) = 1;
                end
            end

        else strcmp(cbtype{r},'a');
            eval(['data = a' num2str(r) '_data;']);
            Output = deal(zeros(ntrials,3));
            for i = 1:ntrials;
                Output(i,1) =  data(i).deckchoice;
                Output(i,2) =  data(i).choice;
                Output(~Output(:,1),:) = [];
            end
            for t = 1:length(Output)-1;
                if Output(t+1,1) == Output(t,1);
                    Output(t,3) = 0;
                else Output(t,3) = 1;
                end
            end
        end
        %Output(end:end,:)=[];
        cd(outdir);
        if ~isempty(Output)
            dlmwrite([cbtype{r},'_r' num2str(r) '_output.txt'],Output,'delimiter','\t','precision','%.6f')
        end
        cd(maindir);
    end
catch ME
    disp(ME.message)
    keyboard
end
```

## Stay_switch_combine_all.m

```matlab
maindir = '<PRIVATE_ROOT>';

subs = private_list;

Stay_or_switch_all = deal(zeros(length(subs),17));
Stay_or_switch_all(:,1) = subs;

%% Put the individual 2 runs into one single matrix %%
try
    for s = 1:length(subs)
        sub = subs(s);

        Afffile2 = sprintf('%s/%d/a_r2_output.txt',maindir,sub);
        if exist(Afffile2,'file')
            Affinput1 = load(Afffile2);
            Afffile4 = sprintf('%s/%d/a_r4_output.txt',maindir,sub);
            Affinput2 = load(Afffile4);
            Affinput1(end:end,:)=[];
            Affinput2(end:end,:)=[];

            Inffile1 = sprintf('%s/%d/i_r1_output.txt',maindir,sub);
            Infinput1 = load(Inffile1);
            Inffile3 = sprintf('%s/%d/i_r3_output.txt',maindir,sub);
            Infinput2 = load(Inffile3);
            Infinput1(end:end,:)=[];
            Infinput2(end:end,:)=[];

        else
            Afffile1 = sprintf('%s/%d/a_r1_output.txt',maindir,sub);
            if ~exist(Afffile1,'file')
                disp('cannot find data!');
                return;
            end
            Affinput1 = load(Afffile1);
            Afffile3 = sprintf('%s/%d/a_r3_output.txt',maindir,sub);
            Affinput2 = load(Afffile3);
            Affinput1(end:end,:)=[];
            Affinput2(end:end,:)=[];

            Inffile2 = sprintf('%s/%d/i_r2_output.txt',maindir,sub);
            Infinput1 = load(Inffile2);
            Inffile4 = sprintf('%s/%d/i_r4_output.txt',maindir,sub);

            Infinput2 = load(Inffile4);
            Infinput1(end:end,:)=[];
            Infinput2(end:end,:)=[];
        end

        Affsum = [Affinput1; Affinput2];
        Infsum = [Infinput1; Infinput2];

        %cd(maindir)
        %str = num2str(sub);
        %if ~isempty(Affsum)
        %    dlmwrite([num2str(sub),'_Affsum.txt'],Affsum,'delimiter','\t','precision','%.6f')
        %end
        %dlmwrite([num2str(sub),'_Infsum.txt'],Infsum,'delimiter','\t','precision','%.6f')

        %%Find specific trials with stay or switch depending on the feedback

        Affstay_1 = Affsum(Affsum(:,2)==1 & Affsum(:,3)==0,3);
        Affstay_1_mean = length(Affstay_1)/length(Affsum);
        Affstay_2 = Affsum(Affsum(:,2)==2 & Affsum(:,3)==0,3);
        Affstay_2_mean = length(Affstay_2)/length(Affsum);
        Affstay_3 = Affsum(Affsum(:,2)==3 & Affsum(:,3)==0,3);
        Affstay_3_mean = length(Affstay_3)/length(Affsum);
        Affstay_4 = Affsum(Affsum(:,2)==4 & Affsum(:,3)==0,3);
        Affstay_4_mean = length(Affstay_4)/length(Affsum);

        Affswitch_1 = Affsum(Affsum(:,2)==1 & Affsum(:,3)==1,3);
        Affswitch_1_mean = length(Affswitch_1)/length(Affsum);
        Affswitch_2 = Affsum(Affsum(:,2)==2 & Affsum(:,3)==1,3);
        Affswitch_2_mean = length(Affswitch_2)/length(Affsum);
        Affswitch_3 = Affsum(Affsum(:,2)==3 & Affsum(:,3)==1,3);
        Affswitch_3_mean = length(Affswitch_3)/length(Affsum);
        Affswitch_4 = Affsum(Affsum(:,2)==4 & Affsum(:,3)==1,3);
        Affswitch_4_mean = length(Affswitch_4)/length(Affsum);

        Infstay_1 = Infsum(Infsum(:,2)==1 & Infsum(:,3)==0,3);
        Infstay_1_mean = length(Infstay_1)/length(Infsum);
        Infstay_2 = Infsum(Infsum(:,2)==2 & Infsum(:,3)==0,3);
        Infstay_2_mean = length(Infstay_2)/length(Infsum);
        Infstay_3 = Infsum(Infsum(:,2)==3 & Infsum(:,3)==0,3);
        Infstay_3_mean = length(Infstay_3)/length(Infsum);
        Infstay_4 = Infsum(Infsum(:,2)==4 & Infsum(:,3)==0,3);
        Infstay_4_mean = length(Infstay_4)/length(Infsum);

        Infswitch_1 = Infsum(Infsum(:,2)==1 & Infsum(:,3)==1,3);
        Infswitch_1_mean = length(Infswitch_1)/length(Infsum);
        Infswitch_2 = Infsum(Infsum(:,2)==2 & Infsum(:,3)==1,3);
        Infswitch_2_mean = length(Infswitch_2)/length(Infsum);
        Infswitch_3 = Infsum(Infsum(:,2)==3 & Infsum(:,3)==1,3);
        Infswitch_3_mean = length(Infswitch_3)/length(Infsum);
        Infswitch_4 = Infsum(Infsum(:,2)==4 & Infsum(:,3)==1,3);
        Infswitch_4_mean = length(Infswitch_4)/length(Infsum);

        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),2) = Affstay_1_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),3) = Affstay_2_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),4) = Affstay_3_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),5) = Affstay_4_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),6) = Affswitch_1_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),7) = Affswitch_2_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),8) = Affswitch_3_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),9) = Affswitch_4_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),10) = Infstay_1_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),11) = Infstay_2_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),12) = Infstay_3_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),13) = Infstay_4_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),14) = Infswitch_1_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),15) = Infswitch_2_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),16) = Infswitch_3_mean;
        Stay_or_switch_all(find(Stay_or_switch_all(:,1)==sub),17) = Infswitch_4_mean;

    end
    cd(maindir)
    str = num2str(sub);
    if ~isempty(Stay_or_switch_all)
        dlmwrite(['Stay_or_switch_all.txt'],Stay_or_switch_all,'delimiter','\t','precision','%.6f')
    end

catch ME
    disp(ME.message)
    keyboard
end
```
