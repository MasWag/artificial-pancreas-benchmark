function train_crlfal_apbench(controller, property, seed, maxEpisodes, mexDir)
% CRLFal's DDPG setup adapted to the benchmark's Python simulator.
addpath(mexDir);
rng(seed, 'twister');
assignin('base', 'APBENCH_CE_FOUND', false);
assignin('base', 'APBENCH_CE_EPISODE', NaN);
assignin('base', 'APBENCH_CE_ROBUSTNESS', NaN);
obsInfo = rlNumericSpec([1 9], 'LowerLimit', -Inf, 'UpperLimit', Inf);
obsInfo.Name = 'caumon_state';
actInfo = rlNumericSpec([1 1], 'LowerLimit', 0, 'UpperLimit', 1);
actInfo.Name = 'meal_fraction';
env = rlFunctionEnv(obsInfo, actInfo, @stepFcn, @resetFcn);

actorLayers = [featureInputLayer(9, 'Normalization', 'none', 'Name', 'state')
    fullyConnectedLayer(256, 'Name', 'a_fc0'); reluLayer('Name', 'a_relu0')
    layerNormalizationLayer('Name', 'a_ln0'); fullyConnectedLayer(128, 'Name', 'a_fc1')
    reluLayer('Name', 'a_relu1'); layerNormalizationLayer('Name', 'a_ln1')
    fullyConnectedLayer(64, 'Name', 'a_fc2'); reluLayer('Name', 'a_relu2')
    fullyConnectedLayer(1, 'Name', 'a_fc_out'); sigmoidLayer('Name', 'a_sigmoid')];
actorOpts = rlRepresentationOptions('LearnRate', 1e-3, 'GradientThreshold', 1);
actor = rlDeterministicActorRepresentation(layerGraph(actorLayers), obsInfo, actInfo, ...
    'Observation', {'state'}, 'Action', {'a_sigmoid'}, actorOpts);

statePath = [featureInputLayer(9, 'Normalization', 'none', 'Name', 'state')
    fullyConnectedLayer(128, 'Name', 'c_s_fc1'); reluLayer('Name', 'c_s_relu1')
    layerNormalizationLayer('Name', 'c_s_ln1')];
actionPath = [featureInputLayer(1, 'Normalization', 'none', 'Name', 'action')
    fullyConnectedLayer(128, 'Name', 'c_a_fc1'); reluLayer('Name', 'c_a_relu1')
    layerNormalizationLayer('Name', 'c_a_ln1')];
commonPath = [concatenationLayer(1, 2, 'Name', 'concat')
    fullyConnectedLayer(256, 'Name', 'c_fc1'); reluLayer('Name', 'c_relu1')
    layerNormalizationLayer('Name', 'c_ln1'); fullyConnectedLayer(128, 'Name', 'c_fc2')
    reluLayer('Name', 'c_relu2'); fullyConnectedLayer(1, 'Name', 'value')];
criticGraph = layerGraph();
criticGraph = addLayers(criticGraph, statePath);
criticGraph = addLayers(criticGraph, actionPath);
criticGraph = addLayers(criticGraph, commonPath);
criticGraph = connectLayers(criticGraph, 'c_s_ln1', 'concat/in1');
criticGraph = connectLayers(criticGraph, 'c_a_ln1', 'concat/in2');
criticOpts = rlRepresentationOptions('LearnRate', 1e-3, 'GradientThreshold', 1);
critic = rlQValueRepresentation(criticGraph, obsInfo, actInfo, ...
    'Observation', {'state'}, 'Action', {'action'}, criticOpts);
agentOpts = rlDDPGAgentOptions('SampleTime', 1, 'TargetSmoothFactor', 1e-3, ...
    'DiscountFactor', 0.99, 'MiniBatchSize', 64, 'ExperienceBufferLength', 1e4);
agentOpts.NoiseOptions.Variance = 0.2;
agentOpts.NoiseOptions.VarianceDecayRate = 1e-5;
agent = rlDDPGAgent(actor, critic, agentOpts);
options = rlTrainingOptions('MaxEpisodes', maxEpisodes, 'MaxStepsPerEpisode', 24, ...
    'ScoreAveragingWindowLength', 10, 'Verbose', false, 'Plots', 'none', ...
    'StopTrainingCriteria', 'Custom', 'StopTrainingValue', @stopOnCE);
fprintf('CRLFal APBENCH %s seed=%d maxEpisodes=%d controller=%s\n', ...
    property, seed, maxEpisodes, controller);
trainingStats = train(agent, env, options); %#ok<NASGU>
fprintf('CRLFAL_DONE ce=%d ce_episode=%g ce_robustness=%g\n', ...
    evalin('base', 'APBENCH_CE_FOUND'), evalin('base', 'APBENCH_CE_EPISODE'), ...
    evalin('base', 'APBENCH_CE_ROBUSTNESS'));
end
