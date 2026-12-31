module FTNCDMFT

# The FTN core and the impurity models are not part of this repository. They are read from
# a copy of https://github.com/hyunyonglee/fork-tensor-networks in the top-level folder
# `fork-tensor-networks/` (see "Requirements and installation" in the README).
const FTN_DIR = normpath(joinpath(@__DIR__, "..", "fork-tensor-networks"))

isfile(joinpath(FTN_DIR, "src", "ForkTensorNetworks.jl")) || error(
    "fork-tensor-networks was not found at $(FTN_DIR).\n" *
    "Download it in the top-level folder of this repository with\n" *
    "    git clone https://github.com/hyunyonglee/fork-tensor-networks\n" *
    "(see \"Requirements and installation\" in the README).")

include(joinpath(FTN_DIR, "src", "ForkTensorNetworks.jl"))
include(joinpath(FTN_DIR, "models", "AndersonImpurityModel.jl"))
include(joinpath(FTN_DIR, "models", "ClusterAndersonImpurityModel.jl"))
include("DMFT/Bath.jl")
include("DMFT/GreensFunction.jl")
include("DMFT/ClusterOuterLoop.jl")
include("DMFT/ComplexTimeSolver.jl")
include("DMFT/DMFTPlots.jl")

end