## Neural network (Flux)

"""
    FitNeuralNetConfig(; fields...)

Train `neural_model` with full-batch Adam. Validation MSE determines the epoch
count, up to `n_epochs` (see `early_stopping.jl`).
"""
Base.@kwdef struct FitNeuralNetConfig <: FitConfig
    neural_network_seed::Xoshiro = Xoshiro(1234)
    return_surrogate::Bool = false
    n_epochs::Int = 100_000
    patience::Int = 100
    validation_seed::Xoshiro = Xoshiro(1234)
end

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitNeuralNetConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data)
    evaluation = evaluation_or_failure(:neuralnet) do
        fit_seconds = @elapsed fit = fit_neural_surrogate(prep, fit_config)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s;
            converged=fit.early_stopping.rounds_trained < fit_config.n_epochs,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(:neuralnet => evaluation)
end

"""
    neural_model(p, rng) -> Flux.Chain

Build a network for `p` inputs with the architecture from the
[Surrogates.jl tutorial](https://docs.sciml.ai/Surrogates/v7.8/neural/#Building-a-surrogate).
"""
neural_model(p::Int, rng::Random.AbstractRNG) = Flux.Chain(
    Flux.Dense(p, 32, Flux.relu; init=Flux.glorot_uniform(rng)),
    Flux.Dense(32, 32, Flux.relu; init=Flux.glorot_uniform(rng)),
    Flux.Dense(32, 1; init=Flux.glorot_uniform(rng)),
)

"""
    fit_neural_surrogate(prep, fit_config) -> (; surrogate, scale, early_stopping)

The validation fit and refit start from the same weights (`neural_network_seed`).
"""
function fit_neural_surrogate(prep::SurrogatePrepped, fit_config::FitNeuralNetConfig)
    Xmat_s, y_s = prep.train_s.X, prep.train_s.y
    p = size(Xmat_s, 2)

    # Flux expects one training point per column.
    Xtrain = Float32.(permutedims(Xmat_s))
    ytrain = reshape(Float32.(y_s), 1, :)

    split = validation_split(length(y_s), VALIDATION_FRACTION, copy(fit_config.validation_seed))
    es = train_neural_model!(
        neural_model(p, copy(fit_config.neural_network_seed)),
        Xtrain[:, split.fit], ytrain[:, split.fit], Xtrain[:, split.validation], ytrain[:, split.validation],
        fit_config.n_epochs, fit_config.patience,
    )
    early_stopping = early_stopping_summary(es, length(split.validation))
    es.round == fit_config.n_epochs &&
        @warn "Neural net fit reached the n_epochs cap ($(fit_config.n_epochs)) before validation mse stalled; raise n_epochs."

    model = train_neural_model!(neural_model(p, copy(fit_config.neural_network_seed)), Xtrain, ytrain, es.best_round)
    return (surrogate=model, scale=prep.train_s.scale, early_stopping=early_stopping)
end

const NEURAL_LOSS = Flux.mse
const NEURAL_OPTIMISER = Flux.Adam(1.0e-3)

function neural_epoch!(model, opt_state, X, y)
    grads = Flux.gradient(model) do m
        NEURAL_LOSS(m(X), y)
    end
    Flux.update!(opt_state, model, grads[1])
    return model
end

function train_neural_model!(model, X, y, n_epochs::Int)
    opt_state = Flux.setup(NEURAL_OPTIMISER, model)
    for _ in 1:n_epochs
        neural_epoch!(model, opt_state, X, y)
    end
    return model
end

function train_neural_model!(model, Xfit, yfit, Xval, yval, n_epochs::Int, patience::Int)
    opt_state = Flux.setup(NEURAL_OPTIMISER, model)
    es = EarlyStopping(patience, MIN_REL_DELTA)
    for _ in 1:n_epochs
        neural_epoch!(model, opt_state, Xfit, yfit)
        keep_training!(es, NEURAL_LOSS(model(Xval), yval)) || break
    end
    return es
end

predict_surrogate(model::Flux.Chain, xs::Vector{SVector{N,Float64}}) where {N} =
    Float64.(vec(model(Float32.(stack(xs)))))
