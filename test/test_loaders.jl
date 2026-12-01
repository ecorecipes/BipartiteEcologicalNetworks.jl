@testset "Empirical loaders (Web-of-Life, Mangal, GloBI) and bundled fixtures" begin
    # 1. Bundled fixtures
    names_b = bundled_network_names()
    @test :weboflife_pollination in names_b
    @test :weboflife_pollination_json in names_b
    @test :mangal_pollination in names_b
    @test :globi_interactions in names_b
    @test :kefi_intertidal in names_b

    wol_csv = load_bundled_network(:weboflife_pollination)
    @test wol_csv isa WeightedBipartiteNetwork
    @test size(wol_csv) == (10, 12)
    @test wol_csv.row_species[1] == "Lavandula_stoechas"
    @test wol_csv.col_species[1] == "Apis_mellifera"
    @test wol_csv.weights[1, 1] == 42.0

    wol_json = load_bundled_network(:weboflife_pollination_json)
    @test wol_json isa WeightedBipartiteNetwork
    @test size(wol_json) == (6, 6)
    @test n_links(wol_json) == 16

    mangal_net = load_bundled_network(:mangal_pollination)
    @test mangal_net isa WeightedBipartiteNetwork
    @test size(mangal_net) == (6, 7)
    @test n_links(mangal_net) == 20
    @test haskey(mangal_net.metadata, :taxonomy)

    globi_ml = load_bundled_network(:globi_interactions)
    @test globi_ml isa MultilayerEcologicalNetwork
    @test :mutualistic in layer_names(globi_ml)
    @test :trophic in layer_names(globi_ml)
    @test :facilitative in layer_names(globi_ml)
    @test :competitive in layer_names(globi_ml)

    globi_bip = load_bundled_network(:globi_interactions; interaction_type="pollinates",
                                     as=:bipartite)
    @test globi_bip isa WeightedBipartiteNetwork
    @test n_rows(globi_bip) == 4 && n_cols(globi_bip) == 3

    kefi = load_bundled_network(:kefi_intertidal)
    @test kefi isa MultilayerEcologicalNetwork
    @test n_species(kefi) == 14 && n_layers(kefi) == 3

    # 2. Direct string parsers: Web-of-Life matrix JSON & binary CSV
    csv_bin = ",Bee_A,Bee_B\nPlant_1,1,0\nPlant_2,1,1\n"
    net_bin = parse_weboflife_csv(csv_bin)
    @test net_bin isa BipartiteNetwork
    @test size(net_bin) == (2, 2) && n_links(net_bin) == 3

    json_mat = """{"row_species":["P1","P2"],"col_species":["A1","A2"],"matrix":[[3,1],[0,2]]}"""
    net_jmat = parse_weboflife_json(json_mat)
    @test net_jmat isa WeightedBipartiteNetwork
    @test net_jmat.weights == [3.0 1.0; 0.0 2.0]

    # 3. Direct Mangal embedded-node array format & multilayer mode
    mangal_arr = """
    [
      {"node_from": {"id": 1, "name": "Bee_A"}, "node_to": {"id": 2, "name": "Plant_1"}, "type": "pollination", "value": 5},
      {"node_from": {"id": 3, "name": "Spider_1"}, "node_to": {"id": 1, "name": "Bee_A"}, "type": "predation", "value": 2}
    ]
    """
    ml_mangal = parse_mangal_json(mangal_arr)
    @test ml_mangal isa MultilayerEcologicalNetwork
    @test :mutualistic in layer_names(ml_mangal)
    @test :trophic in layer_names(ml_mangal)

    # 4. Direct GloBI JSON columnar & array-of-objects formats
    globi_col_json = """
    {
      "columns": ["source_taxon_name", "interaction_type", "target_taxon_name", "count"],
      "data": [
        ["Apis mellifera", "pollinates", "Malus domestica", 12],
        ["Bombus terrestris", "pollinates", "Malus domestica", 9],
        ["Bombus terrestris", "pollinates", "Prunus avium", 5]
      ]
    }
    """
    gn1 = parse_globi_json(globi_col_json)
    @test gn1 isa WeightedBipartiteNetwork
    @test size(gn1) == (2, 2) && sum(gn1.weights) == 26.0

    globi_arr_json = """
    [
      {"source_taxon_name": "Bee", "interaction_type": "pollinates", "target_taxon_name": "Flower", "weight": 4}
    ]
    """
    gn2 = parse_globi_json(globi_arr_json)
    @test gn2 isa WeightedBipartiteNetwork && gn2.weights[1, 1] == 4.0

    # 5. Structured NetworkLoadError on malformed inputs and offline invalid fetch URLs
    @test_throws NetworkLoadError load_bundled_network(:does_not_exist)
    @test_throws NetworkLoadError parse_weboflife_csv("only_header_no_rows")
    @test_throws NetworkLoadError parse_weboflife_csv(",A,B\nP1,not_a_number,1\n")
    @test_throws NetworkLoadError parse_weboflife_json("{invalid json")
    @test_throws NetworkLoadError parse_mangal_json("{}")
    @test_throws NetworkLoadError parse_globi_tsv("colA\tcolB\n1\t2\n")
    @test_throws NetworkLoadError load_weboflife_network("/nonexistent_path_xyz.csv")
    @test_throws NetworkLoadError load_mangal_network("/nonexistent_path_xyz.json")
    @test_throws NetworkLoadError load_globi_network("/nonexistent_path_xyz.tsv")
    @test_throws NetworkLoadError fetch_weboflife_network("demo";
                                                          url="file:///nonexistent_xyz.csv")
    @test_throws NetworkLoadError fetch_mangal_network(1;
                                                       base_url="file:///nonexistent_xyz")
    @test_throws NetworkLoadError fetch_globi_network(; url="file:///nonexistent_xyz.json")
end
