clc;
clear;
close all;

for i=1:9
    eval(['load("subject10',num2str(i),'.dat")']);
end

%% subject data
for i=1:9
    % Acc1 x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,1:3) = subject10',num2str(i),'(:,5:7);']);
    % Gyro x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,4:6) = subject10',num2str(i),'(:,11:13);']);
    % Acc1 x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,7:9) = subject10',num2str(i),'(:,22:24);']);
    % Gyro x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,10:12) = subject10',num2str(i),'(:,28:30);']);
    % Acc1 x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,13:15) = subject10',num2str(i),'(:,39:41);']);
    % Gyro x~z
    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,16:18) = subject10',num2str(i),'(:,45:47);']);

    eval(['subject10',num2str(i),'_HandChestAnkle_AccGyro(:,19) = subject10',num2str(i),'(:,2);']);
end

% window size
ws = 100;

% over lapping or sliding point
sp = 50;

% big feature table
FT_GT = [];

% matrix for storing the number of subject
data_train_test_matrix = [];

% subject 1~9
for i = 1:9
    
    % sliding windows part
    % data_len = size(eval(['subject10', num2str(i), '_HandChestAnkle_AccGyro']), 1);
    % w_total = floor((data_len - ws) / sp) + 1;
    % w_total = fix(((length(subject101)-ws) / sp) + 1);

    eval(['w_total = fix(((length(subject10', num2str(i), ') - ws) / sp) + 1);']);

    for k = 1:w_total
        interval = 1 + (k-1) * sp : ws + (k-1) * sp;
        
        % 1~18 axis
        for j = 0:17
            % FT
            eval(['FT_subject10', num2str(i),'(k,1 + j*6)=mean(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
            eval(['FT_subject10', num2str(i),'(k,2 + j*6)=std(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
            eval(['FT_subject10', num2str(i),'(k,3 + j*6)=max(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
            eval(['FT_subject10', num2str(i),'(k,4 + j*6)=min(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
            eval(['FT_subject10', num2str(i),'(k,5 + j*6)=range(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
            eval(['FT_subject10', num2str(i),'(k,6 + j*6)=var(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval, j+1));']);
        end

        % GT
        eval(['GT_subject10', num2str(i),'(k,1)=mode(subject10', num2str(i), '_HandChestAnkle_AccGyro(interval,19));']);
    end
    
    % FT_GT_subject10x
    eval(['FT_GT_subject10', num2str(i),'=[FT_subject10', num2str(i), ',GT_subject10',num2str(i), '];']);

    % FT_GT big feature table (1~9)
    eval(['FT_GT = [FT_GT; FT_GT_subject10', num2str(i),'];']);

    % matrix for storing subject number (1~9)
    eval(['L', num2str(i),'=length(FT_GT_subject10',num2str(i),');']);
    eval(['data_train_test_matrix_L', num2str(i), '(1:L', num2str(i),',1)=i;']);
    eval(['data_train_test_matrix=[data_train_test_matrix; data_train_test_matrix_L', num2str(i),'];']);
end



%% kfold
% leave one out
% if kFold = 1 -> train 2~9, test 1
for kFold = 1:9
    test = (data_train_test_matrix == kFold);
    train = ~test;
    FT_GT_train = FT_GT(train, :); 
    FT_GT_test = FT_GT(test, :);



    % nb model setup
    modelnb = fitcnb(FT_GT_train(:, 1:108), FT_GT_train(:, 109));
    predictmodel = predict(modelnb, FT_GT_test(:, 1:108));

    %Confusionmatrix
    %eval(['Confusionmatrix_', num2str(kFold), ' = confusionmat(FT_GT_test(:, 109), predictmodel,''Order'',[0 1 2 3 4 5 6 7 12 13 16 17 24]);']);

    % window by window
    predictpoint = [];
    for j = 1:length(predictmodel)
        predictpoint(1 + (j-1) * sp : ws + (j-1) * sp, 1) = predictmodel(j,1);
    end
    
    % append the last point
    eval(['predictpoint(length(predictpoint) + 1 : length(subject10', num2str(kFold),'), 1) = predictmodel(length(predictmodel),1);']);
    
    %Confusionmatrix with sample by sample
    eval(['Confusionmatrix_', num2str(kFold),' = confusionmat(subject10', num2str(kFold),'_HandChestAnkle_AccGyro(: , 19), predictpoint,''Order'', [0 1 2 3 4 5 6 7 12 13 16 17 24]);']);
    
    for i = 1:13
        % one-vs-all acc sen pre
        % TP
        eval(['TP = Confusionmatrix_', num2str(kFold),'(i, i);']);
        % FP
        eval(['FP = sum(Confusionmatrix_', num2str(kFold),'(:, i)) - TP;']);
        % FN
        eval(['FN = sum(Confusionmatrix_', num2str(kFold),'(i, :)) - TP;']);
        % TN
        eval(['TN = sum(sum(Confusionmatrix_', num2str(kFold),')) - TP -FN -FP;']);
    
        ACC = (TP + TN) / (TP + FP + FN + TN);
        SEN = TP / (TP + FN);
        PRE = TP / (TP + FP);

        TotalMatrix(i, 1, kFold) = ACC;
        TotalMatrix(i, 2, kFold) = SEN;
        TotalMatrix(i, 3, kFold) = PRE;
    end
    nbMatrix = TotalMatrix;



    % decision tree model setup
    modeltree = fitctree(FT_GT_train(:, 1:108), FT_GT_train(:, 109));
    predictmodel = predict(modeltree, FT_GT_test(:, 1:108));

    %Confusionmatrix
    %eval(['Confusionmatrix_', num2str(kFold), ' = confusionmat(FT_GT_test(:, 109), predictmodel,''Order'',[0 1 2 3 4 5 6 7 12 13 16 17 24]);']);

    % window by window
    predictpoint = [];
    for j = 1:length(predictmodel)
        predictpoint(1 + (j-1) * sp : ws + (j-1) * sp, 1) = predictmodel(j,1);
    end
    
    % append the last point
    eval(['predictpoint(length(predictpoint) + 1 : length(subject10', num2str(kFold),'), 1) = predictmodel(length(predictmodel),1);']);
    
    %Confusionmatrix with sample by sample
    eval(['Confusionmatrix_', num2str(kFold),' = confusionmat(subject10', num2str(kFold),'_HandChestAnkle_AccGyro(: , 19), predictpoint,''Order'', [0 1 2 3 4 5 6 7 12 13 16 17 24]);']);
    
    for i = 1:13
        % one-vs-all acc sen pre
        % TP
        eval(['TP = Confusionmatrix_', num2str(kFold),'(i, i);']);
        % FP
        eval(['FP = sum(Confusionmatrix_', num2str(kFold),'(:, i)) - TP;']);
        % FN
        eval(['FN = sum(Confusionmatrix_', num2str(kFold),'(i, :)) - TP;']);
        % TN
        eval(['TN = sum(sum(Confusionmatrix_', num2str(kFold),')) - TP -FN -FP;']);
    
        ACC = (TP + TN) / (TP + FP + FN + TN);
        SEN = TP / (TP + FN);
        PRE = TP / (TP + FP);

        TotalMatrix(i, 1, kFold) = ACC;
        TotalMatrix(i, 2, kFold) = SEN;
        TotalMatrix(i, 3, kFold) = PRE;
    end
    treeMatrix = TotalMatrix;



    % knn model setup
    modelknn = fitcknn(FT_GT_train(:, 1:108), FT_GT_train(:, 109), 'NumNeighbors', 3);
    predictmodel = predict(modelknn, FT_GT_test(:, 1:108));

    %Confusionmatrix
    %eval(['Confusionmatrix_', num2str(kFold), ' = confusionmat(FT_GT_test(:, 109), predictmodel,''Order'',[0 1 2 3 4 5 6 7 12 13 16 17 24]);']);

    % window by window
    predictpoint = [];
    for j = 1:length(predictmodel)
        predictpoint(1 + (j-1) * sp : ws + (j-1) * sp, 1) = predictmodel(j,1);
    end
    
    % append the last point
    eval(['predictpoint(length(predictpoint) + 1 : length(subject10', num2str(kFold),'), 1) = predictmodel(length(predictmodel),1);']);
    
    %Confusionmatrix with sample by sample
    eval(['Confusionmatrix_', num2str(kFold),' = confusionmat(subject10', num2str(kFold),'_HandChestAnkle_AccGyro(: , 19), predictpoint,''Order'', [0 1 2 3 4 5 6 7 12 13 16 17 24]);']);
    
    for i = 1:13
        % one-vs-all acc sen pre
        % TP
        eval(['TP = Confusionmatrix_', num2str(kFold),'(i, i);']);
        % FP
        eval(['FP = sum(Confusionmatrix_', num2str(kFold),'(:, i)) - TP;']);
        % FN
        eval(['FN = sum(Confusionmatrix_', num2str(kFold),'(i, :)) - TP;']);
        % TN
        eval(['TN = sum(sum(Confusionmatrix_', num2str(kFold),')) - TP -FN -FP;']);
    
        ACC = (TP + TN) / (TP + FP + FN + TN);
        SEN = TP / (TP + FN);
        PRE = TP / (TP + FP);

        TotalMatrix(i, 1, kFold) = ACC;
        TotalMatrix(i, 2, kFold) = SEN;
        TotalMatrix(i, 3, kFold) = PRE;
    end
    knnMatrix = TotalMatrix;

end



for j = 1:13
    FinalMatrix(j,1,1) = mean(nbMatrix(j,1,:), 'omitnan'); %nb ACC
    FinalMatrix(j,2,1) = mean(nbMatrix(j,2,:), 'omitnan'); %nb SEN
    FinalMatrix(j,3,1) = mean(nbMatrix(j,3,:), 'omitnan'); %nb PRE
    FinalMatrix(j,1,2) = mean(treeMatrix(j,1,:), 'omitnan'); %tree ACC
    FinalMatrix(j,2,2) = mean(treeMatrix(j,2,:), 'omitnan'); %tree SEN
    FinalMatrix(j,3,2) = mean(treeMatrix(j,3,:), 'omitnan'); %tree PRE
    FinalMatrix(j,1,3) = mean(knnMatrix(j,1,:), 'omitnan'); %knn ACC
    FinalMatrix(j,2,3) = mean(knnMatrix(j,2,:), 'omitnan'); %knn SEN
    FinalMatrix(j,3,3) = mean(knnMatrix(j,3,:), 'omitnan'); %knn PRE
end

disp(FinalMatrix)




